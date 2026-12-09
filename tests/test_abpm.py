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
    """v2.2: Kφ decreases with depth (c < 0), so light saturates more at depth and NPP is lower than with Kφ uniform."""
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
