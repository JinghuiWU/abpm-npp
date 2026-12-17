"""pytest: the package reproduces the reference NPP (independent path through the production library) at synthetic pixels."""
from pathlib import Path

import numpy as np
import pandas as pd

from abpm import config as C, model as M, phim as PH

REF = pd.read_csv(Path(__file__).resolve().parent / "reference_points.csv")


def test_reference_points():
    for _, r in REF.iterrows():
        p = PH.phi_on_grid(np.array([r.lat]), np.array([r.lon]), C.season_name(r.doy), np.array([[r.sst]]), blend_deg=0)
        inp = {k: np.array([[r[k]]]) for k in M.IOP_VARS + ["par"]}
        inp["lat"] = np.array([r.lat])
        out, _ = M.run_abpm(inp, p, r.doy)
        np.testing.assert_allclose(p["phi_m"][0, 0], r.phi_m, rtol=1e-5, equal_nan=True)
        np.testing.assert_allclose(out["npp"][0, 0], r.npp, rtol=1e-4, equal_nan=True)


def test_depth_term_off_lowers_npp():
    r = REF.dropna(subset=["npp"]).iloc[0]
    p = PH.phi_on_grid(np.array([r.lat]), np.array([r.lon]), C.season_name(r.doy), np.array([[r.sst]]), blend_deg=0)
    inp = {k: np.array([[r[k]]]) for k in M.IOP_VARS + ["par"]}
    inp["lat"] = np.array([r.lat])
    on, _ = M.run_abpm(inp, p, r.doy)
    off, _ = M.run_abpm(inp, p, r.doy, b_zeta=0.0)
    assert off["npp"][0, 0] < on["npp"][0, 0]


def test_kphi_depth_term_lowers_npp():
    """Kφ decreases with depth (c < 0), so light saturates more at depth and NPP is lower than with Kφ uniform."""
    r = REF.dropna(subset=["npp"]).iloc[0]
    p = PH.phi_on_grid(np.array([r.lat]), np.array([r.lon]), C.season_name(r.doy), np.array([[r.sst]]), blend_deg=0)
    inp = {k: np.array([[r[k]]]) for k in M.IOP_VARS + ["par"]}
    inp["lat"] = np.array([r.lat])
    on, _ = M.run_abpm(inp, p, r.doy)
    off, _ = M.run_abpm(inp, p, r.doy, c_kphi=0.0)
    assert C.settings()["KPHI_DEPTH_C"] < 0
    assert on["npp"][0, 0] < off["npp"][0, 0]


def test_kphi_blending_keeps_class_values_inside_classes():
    """Blending ln Kφ0 changes Kφ0 only near class boundaries; far inside a class it equals the table value."""
    lat = 90 - 0.125 - 0.25 * np.arange(720)
    lon = -180 + 0.125 + 0.25 * np.arange(1440)
    sst = np.full((720, 1440), np.nan)
    a = PH.phi_on_grid(lat, lon, "Summer", sst, wrap=True, blend_kphi=True)["k_phi"]
    b = PH.phi_on_grid(lat, lon, "Summer", sst, wrap=True, blend_kphi=False)["k_phi"]
    ok = np.isfinite(a) & np.isfinite(b)
    r = np.abs(a[ok] / b[ok] - 1)
    assert np.percentile(r, 25) < 1e-5                    # class interiors keep the table value
    assert np.nanmin(a) >= np.nanmin(b) * (1 - 1e-5) and np.nanmax(a) <= np.nanmax(b) * (1 + 1e-5)   # a weighted mean of table values


def _global_phi(season="Summer"):
    lat = 90 - 0.125 - 0.25 * np.arange(720)
    lon = -180 + 0.125 + 0.25 * np.arange(1440)
    return lat, lon, PH.phi_on_grid(lat, lon, season, np.full((720, 1440), 15.0), wrap=True)


def test_no_phi_step_across_basin_boundaries():
    """Between neighbouring cells of the same BIOME but different basins, φm0 changes gradually (basin weights)."""
    _, _, p = _global_phi()
    bio, bas, ln = p["biome"], p["basin"], np.log(p["phi_m"])
    edge = (bio[:, 1:] == bio[:, :-1]) & (bas[:, 1:] != bas[:, :-1]) & np.isfinite(ln[:, 1:]) & np.isfinite(ln[:, :-1])
    edge &= np.isfinite(bas[:, 1:]) & np.isfinite(bas[:, :-1])
    assert edge.sum() > 100
    assert np.percentile(np.abs(ln[:, 1:] - ln[:, :-1])[edge], 95) < 0.1


def test_basin_labels_and_inland_waters():
    lat, lon, p = _global_phi()
    at = lambda la, lo: p["basin"][PH.cell_index(la, lo)]
    assert at(44.6, -3.0) == 2          # inner Bay of Biscay: North Atlantic
    assert at(-33.5, 129.0) == 5        # Great Australian Bight: Indian Ocean
    assert np.isnan(p["phi_m"][PH.cell_index(42.0, 50.5)])     # Caspian Sea: inland, no φm


def test_monte_carlo_table_equals_direct_integration():
    """With more than 30 members the light response comes from a table; the result is that of the direct integration."""
    from abpm import core as A
    z = np.linspace(0, 80, 100)[None, :].repeat(3, 0)
    P = np.array([[10.0], [30.0], [55.0]]) * np.exp(-4.6 * z / 80)
    E = 0.02 * P
    kw = dict(phi_m_cv=0.6, seed=1, diel=True, b_zeta=0.4, c_kphi=-0.8)
    phi, k = np.full(3, 0.03), np.full(3, 6.0)
    sd = A.npp_monte_carlo(z, P, E, phi, k, n_member=31, form="exponential", **kw)
    rng = np.random.default_rng(1)
    ln = lambda cv: np.exp(rng.standard_normal(3) * np.sqrt(np.log1p(cv ** 2)) - 0.5 * np.log1p(cv ** 2))
    v = []
    for _ in range(31):
        fp, fa = ln(0.10), ln(0.35)
        pm = np.clip(phi * ln(0.6), 0, C.PHI_M_MAX)
        v.append(A.npp_from_profiles(z, P * fp[:, None], E * (fp * fa)[:, None], pm, k * ln(0.3), form="exponential", diel=True, b_zeta=0.4, c_kphi=-0.8))
    np.testing.assert_allclose(sd[0], np.mean(v, 0), rtol=1e-5)
    np.testing.assert_allclose(sd[1], np.std(v, 0), rtol=1e-5)
