"""Absorption-based Productivity Model (AbPM), paper Eqs. 1–7 — the numerical code of ``abpm_lib.abpm`` (v2.3.1).

    NPP = ∫0^Zeu ∫400^700 φ(z) · aph(λ) · E(z,λ) dλ dz                    (Eq. 2)
    E(z,λ) = T · PAR · Es(λ) · exp(-Kd(λ) z)                             (Eq. 3)
    φ(z)  = φm(z) · f(PAR(z)/Kφ) · exp(-ν PAR(z)),  PAR(z) = ∫E(z,λ)dλ   (Eq. 7)
    φm(z) = φm0 · exp(b · min(z/Zeu, 1))                                 (depth term, b = PHI_DEPTH_B ≈ 0.398)
    Kφ(z) = Kφ0 · exp(c · min(z/Zeu, 1))                                 (depth term, c = KPHI_DEPTH_C ≈ −0.826)

f is the relative quantum yield: 1/(1+x) (rectangular hyperbola) or (1 − e^{−x})/x (exponential form, consistent with the
Platt-type P–E fits from which Kφ = Ek·DL is derived); with ``diel=True`` light saturation is integrated over a half-sine day.
The production configuration is ``form="exponential", diel=True, b_zeta=0.3983, c_kphi=−0.8256`` (data/abpm_settings.json).
"""
from __future__ import annotations

import numpy as np

from . import config as C
from . import optics as O

_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def light_profiles(par, aph443, kd, zeu, *, wl=None, n_depth: int = C.N_DEPTH, t_surface: float = C.T_AIR_WATER,
                   chunk: int = 4000, dtype=np.float32):
    """Underwater PAR(z) and phytoplankton-absorbed light Eabs(z) on n_depth nodes 0..Zeu.

    par     daily PAR above surface, mol photons m-2 d-1
    aph443  phytoplankton absorption at 443 nm, m-1
    kd      Kd(λ) on ``wl`` (N, nλ), m-1
    zeu     euphotic depth, m
    Returns z (N, K) [m];  PARz (N, K) mol photons m-2 d-1;  Eabs (N, K) mol photons m-3 d-1
    """
    T = O.tables(wl)
    wlv = T["wl"]
    par = np.asarray(par, float)
    n = par.size
    frac = np.linspace(0.0, 1.0, n_depth)
    z = (np.asarray(zeu, float)[:, None] * frac[None, :]).astype(dtype)
    PARz = np.empty((n, n_depth), dtype)
    Eabs = np.empty((n, n_depth), dtype)
    w = np.full(wlv.shape, wlv[1] - wlv[0])
    w[0] = w[-1] = 0.5 * (wlv[1] - wlv[0])                   # exact trapezoid weights
    for s in range(0, n, chunk):
        e = slice(s, min(s + chunk, n))
        aph = O.aph_spectrum(aph443[e], wlv)                 # (n, L)
        e0 = (t_surface * par[e])[:, None] * T["Es"][None, :]  # (n, L)  mol m-2 d-1 nm-1
        att = np.exp(-kd[e][:, None, :] * z[e][:, :, None])  # (n, K, L)
        E = e0[:, None, :] * att
        PARz[e] = (E * w).sum(-1)
        Eabs[e] = (E * (aph * w)[:, None, :]).sum(-1)
    return z, PARz, Eabs


DIEL_STEPS = 24


def light_saturation(x, form: str = "hyperbolic"):
    """Relative quantum yield φ/φm at x = PAR/Kφ: 'hyperbolic' 1/(1+x) or 'exponential' (1 − e^{−x})/x."""
    if form == "hyperbolic":
        return 1.0 / (1.0 + x)
    if form == "exponential":
        xs = np.maximum(x, 1e-6)
        return np.where(x > 1e-6, -np.expm1(-xs) / xs, 1.0)
    raise ValueError(form)


def relative_yield(PARz, k_phi, form: str = "hyperbolic", diel: bool = False, nt: int = DIEL_STEPS):
    """φ/φm for daily PAR(z) and Kφ. diel=True: light follows a half-sine from sunrise to sunset,
    x(t) = x̄·(π/2)·sin(πt/DL); the yield is averaged with weights ∝ absorbed light."""
    x = PARz / k_phi
    if not diel:
        return light_saturation(x, form)
    sh = np.sin(np.pi * (np.arange(nt) + 0.5) / nt) * (np.pi / 2)              # mean(sh) = 1
    acc = np.zeros_like(x, dtype=float)
    for k in range(nt):
        acc += light_saturation(x * sh[k], form) * sh[k]
    return acc / sh.sum()


def phi_depth_factor(z, b_zeta: float = 0.0, zeta_cap: float = C.PHI_ZETA_CAP):
    """exp(b · min(z/Zeu, cap)): φm(z)/φm0 with b = b_zeta, Kφ(z)/Kφ0 with b = c_kphi. Zeu is the last depth node of each
    profile. b = 0 → 1 (uniform with depth)."""
    z = np.asarray(z, float)
    if not b_zeta:
        return np.ones_like(z)
    zeu = z[..., -1:]
    return np.exp(b_zeta * np.minimum(z / np.where(zeu > 0, zeu, np.nan), zeta_cap))


def npp_from_profiles(z, PARz, Eabs, phi_m, k_phi, nu: float = C.NU_PHOTOINHIBITION, *, form: str = "hyperbolic", diel: bool = False,
                      b_zeta: float = 0.0, c_kphi: float = 0.0):
    """Eq. 2 + Eq. 7 → NPP in mg C m-2 d-1. ``phi_m`` is the surface value φm0 (broadcast against N pixels); with
    ``b_zeta`` > 0 it increases with depth as φm0 · exp(b · min(z/Zeu, 1)) (production: b = settings PHI_DEPTH_B).
    ``k_phi`` is likewise the surface value Kφ0; with ``c_kphi`` < 0 it decreases with depth as Kφ0 · exp(c · min(z/Zeu, 1))
    (production: c = settings KPHI_DEPTH_C; 0 = Kφ uniform with depth)."""
    phi_m = np.asarray(phi_m, float)[..., None] * phi_depth_factor(z, b_zeta)
    k_phi = np.asarray(k_phi, float)[..., None] * phi_depth_factor(z, c_kphi)
    phi = phi_m * relative_yield(PARz, k_phi, form, diel) * np.exp(-nu * PARz)
    integrand = phi * Eabs                                    # mol C m-3 d-1
    npp = _TRAPZ(integrand, z, axis=-1)                       # mol C m-2 d-1
    return npp * 1000.0 * C.MOLAR_MASS_C


_YIELD_TABLE = None


def _yield_table():
    """Diel-averaged exponential light response tabulated in ln(PAR / Kφ) (built once)."""
    global _YIELD_TABLE
    if _YIELD_TABLE is None:
        lx = np.linspace(np.log(1e-9), np.log(1e5), 60000)
        _YIELD_TABLE = lx, relative_yield(np.exp(lx)[:, None], 1.0, "exponential", True)[:, 0]
    return _YIELD_TABLE


def npp_monte_carlo(z, PARz, Eabs, phi_m, k_phi, *, phi_m_cv=0.5, k_phi_cv=0.3, rel_par=0.10, rel_aph=0.35,
                    n_member: int = 50, seed: int = 0, nu: float = C.NU_PHOTOINHIBITION, form: str = "hyperbolic", diel: bool = False,
                    b_zeta: float = 0.0, c_kphi: float = 0.0):
    """Per-pixel ensemble mean and standard deviation of NPP (log-normal perturbations of φm, Kφ, PAR and aph)."""
    rng = np.random.default_rng(seed)
    n = PARz.shape[0]

    def ln(cv, size):
        cv = np.broadcast_to(np.asarray(cv, float), (n,))
        s = np.sqrt(np.log1p(cv ** 2))
        return np.exp(rng.standard_normal(size) * s - 0.5 * s ** 2)

    acc = np.zeros(n)
    acc2 = np.zeros(n)
    if form == "exponential" and diel and n_member > 30:
        # many members: same random numbers, but the light response is read from a table instead of integrated over the day per member
        LX, YT = _yield_table()
        dx = LX[1] - LX[0]
        z_, P, E = (np.asarray(x, float) for x in (z, PARz, Eabs))
        zr = np.minimum(z_ / z_[:, -1:], C.PHI_ZETA_CAP)
        dz = np.diff(z_, axis=1)
        tw = np.zeros_like(z_)
        tw[:, :-1] += dz / 2
        tw[:, 1:] += dz / 2
        lp = np.log(np.maximum(P, 1e-30)) - np.log(np.asarray(k_phi, float))[:, None] - c_kphi * zr
        base = tw * E * np.exp(b_zeta * zr) * 1000 * C.MOLAR_MASS_C
        for _ in range(n_member):
            fp = ln(rel_par, n)
            fa = ln(rel_aph, n)
            pm = np.clip(phi_m * ln(phi_m_cv, n), 0, C.PHI_M_MAX)
            j = np.clip((lp + np.log(fp / ln(k_phi_cv, n))[:, None] - LX[0]) / dx, 0, len(LX) - 1.001)
            i = j.astype(np.int32)
            v = pm * fp * fa * ((YT[i] + (j - i) * (YT[i + 1] - YT[i])) * np.exp(-nu * P * fp[:, None]) * base).sum(1)
            acc += v
            acc2 += v * v
        mean = acc / n_member
        return mean, np.sqrt(np.maximum(acc2 / n_member - mean ** 2, 0))
    for _ in range(n_member):
        fp = ln(rel_par, n)
        fa = ln(rel_aph, n)
        pm = np.clip(phi_m * ln(phi_m_cv, n), 0, C.PHI_M_MAX)
        kp = k_phi * ln(k_phi_cv, n)
        v = npp_from_profiles(z, PARz * fp[:, None], Eabs * (fp * fa)[:, None], pm, kp, nu, form=form, diel=diel, b_zeta=b_zeta, c_kphi=c_kphi)
        acc += v
        acc2 += v * v
    mean = acc / n_member
    sd = np.sqrt(np.maximum(acc2 / n_member - mean ** 2, 0))
    return mean, sd
