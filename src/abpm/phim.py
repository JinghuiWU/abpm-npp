"""Maximum quantum yield φm and the light-saturation parameter Kφ on any regular lat/lon grid.

φm comes from the fitted hierarchical model **m5n** (ln φm = season + BIOME×season + BIOME×basin×season + SST slopes; ridge
fit to 8 264 in situ samples), re-predicted with the SST of the scene on the dynamic BIOMES and basins of the season.
Near a boundary between two basins, ln φm is the weighted mean of the predictions for the basins around it
(``basin_weight``: membership diffused over the ocean, σ = 2°), so φm has no step along basin boundaries.
The values returned are the **surface** φm0; φm increases with depth, φm(z) = φm0·exp(b·min(z/Zeu, 1)), b = ``b_zeta`` of the
model file (applied in :func:`abpm.core.npp_from_profiles`).

Kφ (mol photons m⁻² d⁻¹) is the BIOME × season table of the surface value Kφ0 = Ek × day length, from the P–E samples
≤ 10 m normalised to ζ = 0 with the Kφ depth term c; ln Kφ0 is blended across class boundaries like ln φm.
Kφ decreases with depth, Kφ(z) = Kφ0·exp(c·min(z/Zeu, 1)), c = KPHI_DEPTH_C of the settings.

On the 0.25° grid the results are those of the production code of the AbPM paper (``abpm_lib``, AbPM v2.3.1).
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C


# ----------------------------------------------------------------------------
# Model files
# ----------------------------------------------------------------------------
def m5_from_dict(d: dict) -> dict:
    spec = dict(d["spec"])
    spec["terms"] = [tuple(t) for t in spec["terms"]]
    cols = {k: [int(v[0]) if len(v) == 1 else tuple(v) for v in vals] for k, vals in d["cols"].items()}
    return dict(spec=spec, cols=cols, beta=np.asarray(d["beta"]), groups=np.asarray(d["groups"]), hyper=d["hyper"],
                sigma2=float(d["sigma2"]), A_inv=np.asarray(d["A_inv"]), b_zeta=float(d.get("b_zeta", 0.0)),
                zeta_cap=float(d.get("zeta_cap", C.PHI_ZETA_CAP)), version=d.get("version", ""))


@lru_cache(maxsize=1)
def load_model() -> dict:
    """The fitted m5n model (coefficients, design columns, posterior covariance A⁻¹, σ², depth term b_zeta)."""
    with open(C.PHI_MODEL_JSON) as f:
        m = m5_from_dict(json.load(f))
    assert not m["spec"]["terms"], "this package implements m5n (no nutrient / light terms)"
    return m


def _nearest_fill(a, max_cells: float):
    """Gaps of ``a`` filled with the nearest finite cell within ``max_cells`` cells; also returns the cell (iy, ix) used."""
    from scipy.ndimage import distance_transform_edt
    d, (iy, ix) = distance_transform_edt(~np.isfinite(a), return_indices=True)
    out = a[iy, ix]
    out[d > max_cells] = np.nan
    return out, (iy, ix)


@lru_cache(maxsize=4)
def class_maps(season: str, fill_cells: float = 4.0) -> dict:
    """BIOMES of the season, basins, basin weights, ocean mask and the Kφ lookup on the global 0.25° grid. Cells without a
    BIOME in the climatological map (ice edge, coast) take the nearest class within ``fill_cells`` cells (0.25° each);
    inland waters get none. ``basin_weight`` has one row per cell (C order) and one column per basin."""
    import xarray as xr
    with xr.open_dataset(C.BIOMES_NC) as b:
        bio = b[f"biome_{season}"].values.astype(float)
        bas = b.basin.values.astype(float)
        bio[bio < 0], bas[bas < 0] = np.nan, np.nan
        inland = b.inland.values.astype(bool)
        bio[inland] = np.nan
        bio, _ = _nearest_fill(bio, fill_cells)
        bas, (iy, ix) = _nearest_fill(bas, fill_cells)
        bio[inland], bas[inland] = np.nan, np.nan
        out = dict(biome=bio, basin=bas, basin_weight=b.basin_weight.values[:, iy, ix].reshape(b.basin_weight.shape[0], -1).T,
                   ocean=b.ocean.values.astype(bool) & ~inland, lat=b.lat.values, lon=b.lon.values)
    kt = pd.read_csv(C.KPHI_CSV)
    out["kphi_lut"] = kt[kt.season == C.SEASON_ID[season]].set_index("biome").k_phi_filled
    return out


# ----------------------------------------------------------------------------
# m5n prediction
# ----------------------------------------------------------------------------
def _design(df, spec, cols):
    """Dense design row of m5n: intercept | season | BIOME×season | sub-region (BIOME×basin)×season | SST | SST×cell."""
    n = len(df)
    s, b, ba = (df[c].astype(int).to_numpy() for c in ("season", "biome", "basin"))
    sst = (df.sst_sat.to_numpy(float) - spec["sst_mu"]) / spec["sst_sd"]
    blocks = [np.ones((n, 1))]

    def onehot(keys, levels):
        idx = {k: i for i, k in enumerate(levels)}
        M = np.zeros((n, len(levels)))
        j = np.array([idx.get(k, -1) for k in keys])
        M[np.arange(n)[j >= 0], j[j >= 0]] = 1
        return M

    blocks.append(onehot(list(s), cols["season"]))
    Cc = onehot(list(zip(s, b)), cols["cell"])
    blocks.append(Cc)
    blocks.append(onehot(list(zip(s, b, ba)), cols["sub"]))
    blocks.append(sst[:, None])
    blocks.append(Cc * sst[:, None])
    return np.hstack(blocks)


def m5_blended(model, season_id: int, biome, cell, basin_weight, sst, chunk: int = 200_000):
    """m5n prediction (surface ln φm0 and its predictive SD) for many pixels, blended across basin boundaries.

    biome         BIOME of each pixel
    cell          index of the 0.25° cell of each pixel, a row of ``basin_weight`` (cells × basins, rows sum to 1)
    sst           SST of each pixel (°C)

    The design row of a pixel is the weighted mean x = Σ_k w_k x_k of its rows for the basins k, so ln φm = x·β and the
    variance is σ²(1 + x A⁻¹ xᵀ). x_k = x0 + T·x1 is linear in the standardised SST T, and x0, x1 depend only on
    (season, BIOME, basin), so all matrix products are done once per BIOME."""
    biome, cell, sst = np.asarray(biome).astype(int), np.asarray(cell), np.asarray(sst, float)
    sp, Ai, nb = model["spec"], model["A_inv"], basin_weight.shape[1]
    ln, sd = np.empty(biome.size), np.empty(biome.size)
    for b in np.unique(biome):
        mk = lambda t: pd.DataFrame(dict(season=season_id, biome=b, basin=np.arange(1, nb + 1), sst_sat=np.full(nb, t)))
        X0 = _design(mk(sp["sst_mu"]), sp, model["cols"])
        X1 = _design(mk(sp["sst_mu"] + sp["sst_sd"]), sp, model["cols"]) - X0
        b0, b1 = X0 @ model["beta"], X1 @ model["beta"]
        Q00, Q01, Q11 = X0 @ Ai @ X0.T, X0 @ Ai @ X1.T, X1 @ Ai @ X1.T
        p_all = np.flatnonzero(biome == b)
        for c0 in range(0, p_all.size, chunk):
            p = p_all[c0:c0 + chunk]
            W = basin_weight[cell[p]].astype(float)
            W /= W.sum(1, keepdims=True)
            T = (sst[p] - sp["sst_mu"]) / sp["sst_sd"]
            quad = lambda Q: ((W @ Q) * W).sum(1)
            ln[p] = W @ b0 + T * (W @ b1)
            sd[p] = np.sqrt(model["sigma2"] * (1.0 + quad(Q00) + 2 * T * quad(Q01) + T ** 2 * quad(Q11)))
    return ln, sd


def cell_index(lat, lon):
    """Row / column of the global 0.25° grid (lat 90 → −90, lon −180 → 180) containing each latitude / longitude."""
    i = np.clip(np.floor((90.0 - np.asarray(lat, float)) / C.GRID_025).astype(int), 0, int(180 / C.GRID_025) - 1)
    j = np.clip(np.floor((np.asarray(lon, float) + 180.0) / C.GRID_025).astype(int), 0, int(360 / C.GRID_025) - 1)
    return i, j


def phi_on_grid(lat, lon, season: str, sst, *, blend_deg: float = C.GRID_025, wrap: bool = False,
                blend_kphi: bool | None = None) -> dict:
    """φm0 (m5n, surface), its predictive SD of ln φm, Kφ0 (surface), BIOME and basin on the regular grid ``lat`` × ``lon`` (1-D).

    sst        SST (°C) on the same grid; missing SST → class-mean SST (``phi_m_source`` = 2)
    blend_deg  Gaussian blending of ln φm across class boundaries, σ in degrees (production: one 0.25° cell)
    wrap       periodic boundaries for the blending (True only for a complete global grid, as in production)
    blend_kphi blend ln Kφ0 with the same kernel as ln φm (None = settings KPHI_BLEND; production: True)
    """
    from scipy.ndimage import gaussian_filter
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    model, cls = load_model(), class_maps(season)
    i, j = cell_index(lat, lon)
    bio, bas = cls["biome"][np.ix_(i, j)], cls["basin"][np.ix_(i, j)]
    cell = np.isfinite(bio) & np.isfinite(bas)
    s = np.asarray(sst, float)[cell]
    no_sst = ~np.isfinite(s)
    ln_phi = np.full(bio.shape, np.nan)
    ln_sd = np.full(bio.shape, np.nan, np.float32)
    if cell.any():
        flat = (i[:, None] * cls["biome"].shape[1] + j[None, :])[cell]
        ln_phi[cell], ln_sd[cell] = m5_blended(model, C.SEASON_ID[season], bio[cell], flat, cls["basin_weight"],
                                               np.where(no_sst, model["spec"]["sst_mu"], s))
    step = abs(float(lat[1] - lat[0])) if lat.size > 1 else C.GRID_025
    sig = blend_deg / step if blend_deg else 0.0
    mode = "wrap" if wrap else "nearest"
    if sig > 0 and cell.any():
        w = np.isfinite(ln_phi).astype(np.float32)
        sm = gaussian_filter(np.nan_to_num(ln_phi).astype(np.float32), sig, mode=mode) / np.maximum(gaussian_filter(w, sig, mode=mode), 1e-6)
        ln_phi = np.where(np.isfinite(ln_phi), sm, np.nan)
    phi = np.clip(np.exp(ln_phi), C.PHI_M_MIN, C.PHI_M_MAX).astype(np.float32)
    kphi = pd.Series(np.nan_to_num(bio, nan=-1).ravel()).map(cls["kphi_lut"]).to_numpy().reshape(bio.shape)
    kphi = np.where(cell, kphi, np.nan)
    if blend_kphi is None:
        blend_kphi = bool(C.settings().get("KPHI_BLEND", False))
    if blend_kphi and sig > 0 and cell.any():
        lk = np.log(kphi)
        w = np.isfinite(lk).astype(np.float32)
        sm = gaussian_filter(np.nan_to_num(lk).astype(np.float32), sig, mode=mode) / np.maximum(gaussian_filter(w, sig, mode=mode), 1e-6)
        kphi = np.where(np.isfinite(lk), np.exp(sm), np.nan)
    kphi = kphi.astype(np.float32)
    src = np.zeros(bio.shape, np.int8)
    src[cell] = np.where(no_sst, 2, 1)
    return dict(phi_m=phi, phi_m_unc=ln_sd, k_phi=kphi, biome=bio.astype(np.float32),
                basin=bas.astype(np.float32), phi_m_source=src, ocean=cls["ocean"][np.ix_(i, j)])
