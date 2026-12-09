"""Maximum quantum yield φm and the light-saturation parameter Kφ on any regular lat/lon grid.

φm comes from the fitted hierarchical model **m5n** (ln φm = season + BIOME×season + BIOME×basin×season + SST slopes; ridge
fit to 8 393 in situ samples), re-predicted with the SST of the scene on the dynamic BIOMES and basins of the season.
The values returned are the **surface** φm0; AbPM v2.1 lets φm increase with depth, φm(z) = φm0·exp(b·min(z/Zeu, 1)),
b = ``b_zeta`` of the model file (applied in :func:`abpm.core.npp_from_profiles`).

Kφ (mol photons m⁻² d⁻¹) is the BIOME × season table of the surface value Kφ0 = Ek × day length, from the P–E samples
≤ 10 m normalised to ζ = 0 with the Kφ depth term c (v2.2); ln Kφ0 is blended across class boundaries like ln φm.
AbPM v2.2 lets Kφ decrease with depth, Kφ(z) = Kφ0·exp(c·min(z/Zeu, 1)), c = KPHI_DEPTH_C of the settings.

The m5n design and prediction are those of ``abpm_lib.phimodels`` / ``pacelib`` without change; on the 0.25° and the PACE
4 km grids the class maps, the SST gap filling and the class-boundary blending reproduce the production product.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

LN_MIN, LN_MAX = np.log(C.PHI_M_MIN), np.log(C.PHI_M_MAX)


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
    from scipy.ndimage import distance_transform_edt
    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    d, (iy, ix) = distance_transform_edt(bad, return_indices=True)
    out = a[iy, ix]
    out[d > max_cells] = np.nan
    return out


@lru_cache(maxsize=4)
def class_maps(season: str, fill_cells: float = 4.0) -> dict:
    """BIOMES of the season, basins, ocean mask and the Kφ lookup on the global 0.25° grid. Cells without a BIOME in the
    climatological map (ice edge, coast) take the nearest class within ``fill_cells`` cells (0.25° each)."""
    import xarray as xr
    with xr.open_dataset(C.BIOMES_NC) as b:
        bio = b[f"biome_{season}"].values.astype(float)
        bas = b.basin.values.astype(float)
        bio[bio < 0], bas[bas < 0] = np.nan, np.nan
        out = dict(biome=_nearest_fill(bio, fill_cells), basin=_nearest_fill(bas, fill_cells), ocean=b.ocean.values.astype(bool),
                   lat=b.lat.values, lon=b.lon.values)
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


def m5_fast(model, season_id: int, biome, basin, sst):
    """Exact m5n prediction (surface ln φm0 and its predictive SD) for many pixels.

    The design row is linear in the standardised SST, x = x0 + T·x1, so ln φm = x0·β + T·x1·β and
    x A⁻¹ xᵀ = q00 + 2T q01 + T² q11, where x0, x1 depend only on (season, BIOME, basin)."""
    biome, basin, sst = (np.asarray(v) for v in (biome, basin, sst))
    sp = model["spec"]
    combos, inv = np.unique(np.column_stack([biome.astype(int), basin.astype(int)]), axis=0, return_inverse=True)
    inv = inv.ravel()
    mk = lambda s: pd.DataFrame(dict(season=season_id, biome=combos[:, 0], basin=combos[:, 1], sst_sat=s))
    X0 = _design(mk(np.full(len(combos), sp["sst_mu"])), sp, model["cols"])
    Xa = _design(mk(np.full(len(combos), sp["sst_mu"] + sp["sst_sd"])), sp, model["cols"])
    X1 = Xa - X0
    b0, b1 = X0 @ model["beta"], X1 @ model["beta"]
    Ai = model["A_inv"]
    q00 = np.einsum("ij,jk,ik->i", X0, Ai, X0)
    q01 = np.einsum("ij,jk,ik->i", X0, Ai, X1)
    q11 = np.einsum("ij,jk,ik->i", X1, Ai, X1)
    T = (sst.astype(float) - sp["sst_mu"]) / sp["sst_sd"]
    ln = np.clip(b0[inv] + T * b1[inv], LN_MIN, LN_MAX)
    sd = np.sqrt(model["sigma2"] * (1.0 + q00[inv] + 2 * T * q01[inv] + T ** 2 * q11[inv]))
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
    blend_kphi blend ln Kφ0 with the same kernel as ln φm (None = settings KPHI_BLEND; production v2.2: True)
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
        ln_phi[cell], ln_sd[cell] = m5_fast(model, C.SEASON_ID[season], bio[cell], bas[cell], np.where(no_sst, model["spec"]["sst_mu"], s))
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
