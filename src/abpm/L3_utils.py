"""AbPM net primary production from NASA Level-3 mapped (L3m) granules.

    import earthaccess
    from abpm import L3_utils
    ds = L3_utils.estimate_npp(iop_file, par_file, sst_file, bbox=(-75, 30, -60, 45))

works for daily (DAY), 8-day (8D) and monthly (MO) PACE OCI L3m granules at 4 km or 0.1°, and for any regular grid of the
same IOP variables. The production product of the AbPM paper is the monthly one; ``coarsen=6`` on the 4 km grid gives the
0.25° product (add ``n_mc`` for the Monte-Carlo uncertainty; the paper uses 500 members).
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import xarray as xr

from . import __version__
from . import config as C
from . import io as IO
from . import model as M
from . import phim as PH

VAR_META = {
    "npp": dict(long_name="Net primary production, absorption-based productivity model (AbPM v2.3.1)", units="mg C m-2 day-1",
                standard_name="net_primary_productivity_of_biomass_expressed_as_carbon_per_unit_area_in_sea_water"),
    "npp_unc": dict(long_name="1-sigma uncertainty of NPP (Monte-Carlo of phi_m, K_phi, PAR and aph)", units="mg C m-2 day-1"),
    "phi_m": dict(long_name="Surface maximum quantum yield phi_m0 (m5n: season x BIOME x basin + SST, blended across basins); "
                            "phi_m(z) = phi_m0 * exp(b * min(z/Zeu, 1))", units="mol C (mol photons)-1"),
    "phi_m_unc": dict(long_name="Predictive 1-sigma of ln(phi_m)", units="1"),
    "phi_m_source": dict(long_name="phi_m source: 0 none, 1 m5n with the scene SST, 2 m5n with the class-mean SST (SST missing)", units="1"),
    "k_phi": dict(long_name="Surface K_phi0 = Ek x day length (BIOME x season table, blended); K_phi(z) = K_phi0 exp(c min(z/Zeu,1))", units="mol photons m-2 day-1"),
    "biome": dict(long_name="Dynamic O-BGC BIOME of the season (1-16)", units="1"),
    "basin": dict(long_name="Ocean basin (1 ARC, 2 NATL, 3 SATL, 4 MED, 5 IND, 6 NPAC, 7 SPAC, 8 SO)", units="1"),
    "zeu": dict(long_name="Euphotic zone depth (Lee et al. 2007; fallback 1 % PAR depth from Kd)", units="m"),
    "eabs": dict(long_name="Light absorbed by phytoplankton between 0 and Zeu", units="mol photons m-2 day-1"),
    "aph_443": dict(long_name="Phytoplankton absorption at 443 nm used by AbPM (GIOP aph_442)", units="m-1"),
    "par": dict(long_name="Daily PAR above the surface", units="mol photons m-2 day-1"),
    "sst": dict(long_name="Sea surface temperature used for phi_m", units="degree_C"),
}


def estimate_npp(iop_file, par_file, sst_file, bbox=None, *, coarsen: int = 1, n_mc: int = 0, n_workers: int = 1,
                 doy: int | None = None, b_zeta: float | None = None, c_kphi: float | None = None, progress: bool = True) -> xr.Dataset:
    """AbPM NPP (mg C m⁻² d⁻¹) for the ocean pixels of one L3m scene.

    Parameters
    ----------
    iop_file, par_file, sst_file
        PACE OCI L3m IOP granule (GIOP aph_442, adg_442, adg_s, bbp_442, bbp_s), PACE OCI L3m PAR granule of the same period,
        and an SST granule (MODIS-Aqua L3m ``sst`` in °C as in production, or GHRSST MUR ``analysed_sst`` in K). Local paths,
        URLs or the file-like objects returned by ``earthaccess.open``.
    bbox : (lon_min, lat_min, lon_max, lat_max), optional
        Region to compute. ``None`` computes the whole globe (≈ 16 million pixels at 4 km: use ``n_workers``).
    coarsen : int
        Block-average the inputs by ``coarsen`` × ``coarsen`` before AbPM (6 on the PACE 4 km grid = the 0.25° product).
    n_mc : int
        Monte-Carlo members for the uncertainty layer ``npp_unc`` (the paper uses 500; 0 = off).
    n_workers : int
        Processes for the AbPM integral (fork start method on Linux/macOS).
    doy : int, optional
        Day of year for the season and the noon solar zenith angle; default = middle of the granule's time coverage.
    b_zeta : float, optional
        Depth term of φm, φm(z) = φm0·exp(b·min(z/Zeu, 1)); default = production value 0.398 (0 = uniform φm).
    c_kphi : float, optional
        Depth term of Kφ, Kφ(z) = Kφ0·exp(c·min(z/Zeu, 1)); default = production value −0.826 (0 = uniform Kφ).

    Returns
    -------
    xarray.Dataset with ``npp``, ``npp_unc`` (if n_mc), ``phi_m`` (surface φm0), ``phi_m_unc``, ``phi_m_source``, ``k_phi`` (surface Kφ0),
    ``biome``, ``basin``, ``zeu``, ``eabs``, ``aph_443``, ``par`` and ``sst`` on the (coarsened) IOP grid inside ``bbox``.
    """
    inp = IO.read_inputs(iop_file, par_file, sst_file, bbox)
    t0, t1 = inp["time_coverage"]
    mid = t0 + (t1 - t0) / 2
    doy = int(mid.dayofyear) if doy is None else int(doy)
    season = C.season_name(doy)
    lat, lon = inp["lat"], inp["lon"]
    f025 = IO.block_factor(lat)
    # 0.25° block-mean SST fills the gaps of a finer SST field (production rule at 4 km)
    sst = inp["sst"]
    if f025 > 1:
        sst025 = IO.block_mean(sst, f025)
        up = np.repeat(np.repeat(sst025, f025, 0), f025, 1)[: sst.shape[0], : sst.shape[1]]
        if up.shape == sst.shape:
            sst = np.where(np.isfinite(sst), sst, up)
    fields = {k: inp[k] for k in M.IOP_VARS + ["par"]}
    if coarsen > 1:
        fields = {k: IO.block_mean(v, coarsen) for k, v in fields.items()}
        sst = IO.block_mean(inp["sst"], coarsen)
        lat, lon = lat[: lat.size - lat.size % coarsen].reshape(-1, coarsen).mean(1), lon[: lon.size - lon.size % coarsen].reshape(-1, coarsen).mean(1)
    whole_globe = bbox is None and lat.size * abs(lat[1] - lat[0]) > 179.9 and lon.size * abs(lon[1] - lon[0]) > 359.9
    phi = PH.phi_on_grid(lat, lon, season, sst, wrap=whole_globe)
    # crop to the bounding box
    if bbox is not None:
        lo0, la0, lo1, la1 = bbox
        ii = np.flatnonzero((lat >= la0) & (lat <= la1))
        jj = np.flatnonzero((lon >= lo0) & (lon <= lo1))
        sl = np.s_[ii[0]:ii[-1] + 1, jj[0]:jj[-1] + 1]
        lat, lon = lat[ii[0]:ii[-1] + 1], lon[jj[0]:jj[-1] + 1]
        fields = {k: v[sl] for k, v in fields.items()}
        sst = sst[sl]
        phi = {k: v[sl] for k, v in phi.items()}
    fields["lat"] = lat
    if progress:
        print(f"AbPM {__version__}: {season} (DOY {doy}), grid {lat.size} × {lon.size}, "
              f"{int(M.valid_mask(fields).sum())} valid pixels")
    out, info = M.run_abpm(fields, phi, doy, n_mc=n_mc, n_workers=n_workers, b_zeta=b_zeta, c_kphi=c_kphi,
                           progress=progress)
    layers = dict(npp=out["npp"])
    if n_mc:
        layers["npp_unc"] = out["npp_unc"]
    layers.update(phi_m=phi["phi_m"], phi_m_unc=phi["phi_m_unc"], phi_m_source=phi["phi_m_source"], k_phi=phi["k_phi"],
                  biome=phi["biome"], basin=phi["basin"], zeu=out["zeu"], eabs=out["eabs"], aph_443=out["aph443"],
                  par=fields["par"], sst=sst)
    ds = xr.Dataset({k: (("lat", "lon"), v, VAR_META.get(k, {})) for k, v in layers.items()},
                    coords=dict(lat=("lat", lat, dict(units="degrees_north")), lon=("lon", lon, dict(units="degrees_east"))))
    ds.attrs = dict(
        title="AbPM net primary production", npp_model=f"AbPM v{__version__} (Wu et al.)",
        time_coverage_start=str(t0), time_coverage_end=str(t1), season=season, day_of_year=doy,
        input_iop=inp["iop_name"], input_sst=inp["sst_source"], light_response=info["form"], diel=str(info["diel"]),
        phi_m_depth_b=info["b_zeta"], phi_m_depth_profile="phi_m(z) = phi_m0 * exp(b * min(z/Zeu, 1))",
        k_phi_depth_c=info["c_kphi"], k_phi_depth_profile="K_phi(z) = K_phi0 * exp(c * min(z/Zeu, 1))",
        monte_carlo_members=n_mc, coarsen=coarsen,
        date_created=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        references="Wu et al., An absorption-based productivity model with dynamic BIOMES: scaling in-situ quantum yields "
                   "to global satellite estimates of ocean net primary production (RSE, in revision)")
    return ds


def integrate(ds: xr.Dataset, days: float | None = None, var: str = "npp") -> dict:
    """Area integral of ``var`` over the valid pixels: Tg C per day (and Pg C over ``days`` days if given)."""
    npp = ds[var].values
    area = IO.cell_area_m2(ds.lat.values, ds.lon.values)
    ok = np.isfinite(npp)
    tg_day = float(np.sum(npp[ok] * area[ok]) * 1e-15)                    # mg C → Tg C
    out = dict(n_pixels=int(ok.sum()), area_km2=float(area[ok].sum() * 1e-6), mean_mgC_m2_d=float(np.sum(npp[ok] * area[ok]) / area[ok].sum()),
               TgC_per_day=tg_day)
    if days:
        out["PgC"] = tg_day * days * 1e-3
    return out
