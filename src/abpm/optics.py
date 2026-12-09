"""Bio-optical building blocks of AbPM (Wu et al., paper Eqs. 3–6), unchanged from ``abpm_lib.optics``.

* Lookup tables: normalised surface spectrum Es(λ) (Zoffoli et al. 2018), HOPE aph shape coefficients a0(λ), a1(λ)
  (Lee et al. 1999), pure-water aw(λ) (Pope & Fry 1997) and seawater bbw(λ) (Zhang et al. 2009).
* QAA v6 (Lee et al. 2002/2014) for the optional QAA sensitivity branch.
* Kd(λ) after Lee et al. (2005) and Zeu after Lee et al. (2007).
* Day length and noon solar zenith angle.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.io import loadmat

from . import config as C

_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# aw: Pope & Fry (1997); bbw: Zhang, Hu & He (2009) seawater (S = 35, T = 20 °C) / 2 — the same pure-seawater
# scattering as NASA GIOP.
WATER_FILE = "water_iops_PopeFry_ZHH2009.csv"


# ----------------------------------------------------------------------------
# Lookup tables
# ----------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _tables_cached(wl_key: tuple) -> dict:
    wl = np.asarray(wl_key, dtype=float)
    es = loadmat(C.LIB_DATA_DIR / "Es.mat")["Es"]
    ap = loadmat(C.LIB_DATA_DIR / "aph_para.mat")["aph_para"]
    w = pd.read_csv(C.LIB_DATA_DIR / WATER_FILE)

    es_wl = PchipInterpolator(es[:, 0], es[:, 1])(wl)
    if wl.size > 1:
        es_wl = es_wl / _TRAPZ(es_wl, wl)              # ∫Es dλ = 1 on this grid (nm-1)
    a0 = PchipInterpolator(ap[:, 4], ap[:, 5])(wl)
    a1 = PchipInterpolator(ap[:, 4], ap[:, 6])(wl)
    aw = np.interp(wl, w["wl"], w["aw"])
    bbw = np.interp(wl, w["wl"], w["bbw"])
    return dict(wl=wl, Es=es_wl, a0=a0, a1=a1, aw=aw, bbw=bbw)


def tables(wl=None) -> dict:
    """Lookup tables interpolated onto ``wl`` (default: config.WL_GRID, 400–700 nm every 5 nm)."""
    wl = C.WL_GRID if wl is None else np.asarray(wl, float)
    return _tables_cached(tuple(np.round(wl, 6)))


def water_iop(wavelength) -> tuple[float, float]:
    """aw, bbw at one or more wavelengths (nm)."""
    w = pd.read_csv(C.LIB_DATA_DIR / WATER_FILE)
    return np.interp(wavelength, w["wl"], w["aw"]), np.interp(wavelength, w["wl"], w["bbw"])


# ----------------------------------------------------------------------------
# Sun geometry
# ----------------------------------------------------------------------------
def solar_declination(doy):
    """Solar declination (deg), Spencer (1971)."""
    g = 2 * np.pi * (np.asarray(doy, float) - 1) / 365.0
    d = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
         + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    return np.degrees(d)


def day_length_hours(lat, doy):
    """Astronomical day length (h). Polar day -> 24, polar night -> 0."""
    lat = np.radians(np.asarray(lat, float))
    dec = np.radians(solar_declination(doy))
    x = -np.tan(lat) * np.tan(dec)
    return 24.0 / np.pi * np.arccos(np.clip(x, -1.0, 1.0))


def noon_zenith_deg(lat, doy, max_deg: float = 80.0):
    """Solar zenith at local noon, capped (Kd/Zeu formulas are not valid at grazing sun)."""
    return np.minimum(np.abs(np.asarray(lat, float) - solar_declination(doy)), max_deg)


# ----------------------------------------------------------------------------
# Spectral IOPs
# ----------------------------------------------------------------------------
def aph_spectrum(aph443, wl=None):
    """Eq. 5, HOPE model (Lee et al. 1999): aph(λ) = [a0(λ) + a1(λ) ln aph(440)] · aph(440).
    The a0/a1 table is normalised at 440 nm; the satellite aph at 442/443 nm is used for aph(440)."""
    T = tables(wl)
    x = np.asarray(aph443, float)[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = x * (T["a0"] + T["a1"] * np.log(x))
    return np.maximum(out, 0.0)


def qaa_v6(rrs: dict, wl=None):
    """QAA v6 (Lee et al. 2002; 2014 update) from above-water Rrs (sr-1).

    rrs: dict with keys 412, 443, 490 (or 488), 555 (or 547/551), 670 (or 667) → arrays.
    Returns dict with a(λ), bb(λ) on ``wl`` and aph443, adg443, bbp443, eta.
    """
    def pick(*keys):
        for k in keys:
            if k in rrs:
                return np.asarray(rrs[k], float), float(k)
        raise KeyError(keys)

    R412, _ = pick(412, 413)
    R443, _ = pick(443, 442)
    R490, l490 = pick(490, 488, 489, 486)
    R555, l555 = pick(555, 551, 547, 560)
    R670, l670 = pick(670, 667, 665, 671)

    def below(R):
        return R / (0.52 + 1.7 * R)

    r412, r443, r490, r555, r670 = map(below, (R412, R443, R490, R555, R670))
    g0, g1 = 0.089, 0.1245

    def u_of(r):
        return (-g0 + np.sqrt(g0 ** 2 + 4 * g1 * r)) / (2 * g1)

    aw555, bbw555 = water_iop(l555)
    aw670, bbw670 = water_iop(l670)
    with np.errstate(invalid="ignore", divide="ignore"):
        chi = np.log10((r443 + r490) / (r555 + 5 * r670 ** 2 / r490))
        a555 = aw555 + 10 ** (-1.146 - 1.366 * chi - 0.469 * chi ** 2)
        bbp555 = u_of(r555) * a555 / (1 - u_of(r555)) - bbw555
        a670 = aw670 + 0.39 * (R670 / (R443 + R490)) ** 1.14
        bbp670 = u_of(r670) * a670 / (1 - u_of(r670)) - bbw670
        use670 = R670 >= 0.0015
        bbp0 = np.where(use670, bbp670, bbp555)
        l0 = np.where(use670, l670, l555)
        eta = 2.0 * (1 - 1.2 * np.exp(-0.9 * r443 / r555))

        def bbp_at(lam):
            return bbp0 * (l0 / lam) ** eta

        aw412, bbw412 = water_iop(412.0)
        aw443, bbw443 = water_iop(443.0)
        a412 = (1 - u_of(r412)) * (bbw412 + bbp_at(412.0)) / u_of(r412)
        a443 = (1 - u_of(r443)) * (bbw443 + bbp_at(443.0)) / u_of(r443)
        ratio = r443 / r555
        zeta = 0.74 + 0.2 / (0.8 + ratio)
        S = 0.015 + 0.002 / (0.6 + ratio)
        xi = np.exp(S * (442.5 - 415.5))
        adg443 = ((a412 - zeta * a443) - (aw412 - zeta * aw443)) / (xi - zeta)
        aph443 = a443 - adg443 - aw443
    T = tables(wl)
    wlg = T["wl"]
    aph = aph_spectrum(np.where(aph443 > 0, aph443, np.nan), wlg)
    adg = adg443[..., None] * np.exp(-S[..., None] * (wlg - 443.0))
    bbp = bbp0[..., None] * (l0[..., None] / wlg) ** eta[..., None]
    return dict(a=T["aw"] + aph + adg, bb=T["bbw"] + bbp, aph443=aph443, adg443=adg443,
                bbp443=bbp_at(443.0), eta=eta)


# ----------------------------------------------------------------------------
# Attenuation and euphotic depth
# ----------------------------------------------------------------------------
def kd_lee2005(a, bb, theta_s_deg):
    """Eq. 4, Lee et al. (2005): Kd = (1+0.005 θs) a + 4.18 (1 - 0.52 e^(-10.8 a)) bb."""
    th = np.asarray(theta_s_deg, float)[..., None] if np.ndim(a) > np.ndim(theta_s_deg) else theta_s_deg
    return (1.0 + 0.005 * th) * a + 4.18 * (1.0 - 0.52 * np.exp(-10.8 * a)) * bb


def zeu_lee2007(a490, bb490, theta_s_deg=30.0):
    """1 % PAR euphotic depth from a(490), bb(490) — Lee et al. (2007); θs can be an array (noon zenith)."""
    chi0, chi1, chi2 = -0.057, 0.48245, 4.2213
    th0, th1, th2 = 0.18319, 0.70238, -2.5673
    al0, al1, al2 = 0.09, 1.46545, -0.6666
    phi = np.radians(theta_s_deg)
    a490 = np.asarray(a490, float)
    bb490 = np.asarray(bb490, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        K1 = (chi0 + chi1 * np.sqrt(a490) + chi2 * bb490) * (1 + al0 * np.sin(phi))
        K2 = (th0 + th1 * a490 + th2 * bb490) * (al1 + al2 * np.cos(phi))
        y1 = (K1 ** 2 - K2 ** 2 - 2 * 4.605 * K1) / K1 ** 2
        y2 = (4.605 ** 2 - 2 * 4.605 * K1) / K1 ** 2
        y3 = 4.605 ** 2 / K1 ** 2
        Q = (y1 ** 2 - 3 * y2) / 9
        R = (2 * y1 ** 3 - 9 * y1 * y2 + 27 * y3) / 54
        theta = np.arccos(np.clip(R / np.sqrt(Q ** 3), -1, 1))
        zeu = -2 * np.sqrt(Q) * np.cos((theta - 2 * np.pi) / 3) - y1 / 3
    return np.where(np.isfinite(zeu) & (zeu > 0), zeu, np.nan)


def zeu_from_kd(kd, wl=None, frac: float = 0.01, z_max: float = 400.0, n_iter: int = 30):
    """Depth where spectrally-integrated PAR(z)/PAR(0-) = frac, using Es(λ) and Kd(λ) (bisection)."""
    T = tables(wl)
    w = T["Es"] * np.gradient(T["wl"])
    kd = np.asarray(kd, float)
    lo = np.zeros(kd.shape[:-1])
    hi = np.full(kd.shape[:-1], z_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f = (w * np.exp(-kd * mid[..., None])).sum(-1) / w.sum()
        above = f > frac
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    z = 0.5 * (lo + hi)
    return np.where(np.isfinite(kd).all(-1), z, np.nan)
