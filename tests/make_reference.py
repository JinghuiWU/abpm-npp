"""Builds tests/reference_points.csv: AbPM NPP at synthetic pixels, checked against an independent path through the production
library abpm_lib (AbPM_DynamicBIOMES): its optics, light field and light response, with the v2.1 φm depth term and the
v2.2 Kφ depth term written out here (abpm_lib itself has Kφ uniform with depth). Run once by the maintainer:
    ABPM_LIB=<path to AbPM_DynamicBIOMES> python tests/make_reference.py
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from abpm import model as M, phim as PH, config as C
sys.path.insert(0, os.environ["ABPM_LIB"])
from abpm_lib import abpm as A0, optics as O0

rng = np.random.default_rng(1)
n = 40
lat = rng.uniform(-60, 60, n); lon = rng.uniform(-170, 170, n); doy = rng.choice([30, 120, 200, 300], n)
df = pd.DataFrame(dict(lat=lat, lon=lon, doy=doy, sst=np.clip(28 - 0.4 * np.abs(lat) + rng.normal(0, 1, n), -1.5, 30),
                       par=rng.uniform(5, 60, n), aph_442=10 ** rng.uniform(-2.5, -0.7, n), adg_442=10 ** rng.uniform(-2.5, -0.8, n),
                       adg_s=rng.uniform(0.012, 0.02, n), bbp_442=10 ** rng.uniform(-3.5, -2, n), bbp_s=rng.uniform(0.5, 1.8, n)))
rows = []
for i, r in df.iterrows():
    season = C.season_name(r.doy)
    p = PH.phi_on_grid(np.array([r.lat]), np.array([r.lon]), season, np.array([[r.sst]]), blend_deg=0)
    inp = {k: np.array([[r[k]]]) for k in M.IOP_VARS + ["par"]}; inp["lat"] = np.array([r.lat])
    out, _ = M.run_abpm(inp, p, r.doy)
    # independent path through abpm_lib
    I = M.iops_giop(*(np.array([r[k]]) for k in M.IOP_VARS))
    th = O0.noon_zenith_deg(np.array([r.lat]), r.doy)
    kd = O0.kd_lee2005(I["a"], I["bb"], th)
    zeu = O0.zeu_lee2007(I["a"][:, 18], I["bb"][:, 18], th); zeu = np.where(np.isfinite(zeu) & (zeu > 2), zeu, O0.zeu_from_kd(kd))
    z, PARz, E = A0.light_profiles(np.array([r.par]), np.array([r.aph_442]), kd, zeu)
    S = C.settings()
    zc = np.minimum(z / z[:, -1:], 1.0)
    phi_z = p["phi_m"].ravel()[:, None] * np.exp(S["PHI_DEPTH_B"] * zc)
    kphi_z = p["k_phi"].ravel()[:, None] * np.exp(S["KPHI_DEPTH_C"] * zc)
    f = A0.relative_yield(PARz, kphi_z, "exponential", True) * np.exp(-C.NU_PHOTOINHIBITION * PARz)
    n0 = np.trapezoid(phi_z * f * E, z, axis=-1) * 1000.0 * C.MOLAR_MASS_C
    rows.append(dict(phi_m=float(p["phi_m"][0, 0]), k_phi=float(p["k_phi"][0, 0]), npp=float(out["npp"][0, 0]), npp_abpm_lib=float(n0[0])))
R = pd.concat([df, pd.DataFrame(rows)], axis=1)
print("max rel diff package vs abpm_lib:", float(np.nanmax(np.abs(R.npp / R.npp_abpm_lib - 1))), "valid", int(R.npp.notna().sum()))
R.drop(columns="npp_abpm_lib").to_csv(HERE / "reference_points.csv", index=False)
