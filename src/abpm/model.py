"""AbPM for many pixels: GIOP optics → Kd(λ) (Lee 2005), Zeu (Lee 2007) → light field → depth- and wavelength-resolved NPP.

The pixel functions are those of ``pacelib`` / ``abpm_pace`` (``iops_giop``, ``valid_mask``, ``_optics_chunk``,
``_abpm_worker``, ``run_abpm``) with the depth terms of φm (v2.1) and Kφ (v2.2). The Monte-Carlo seed of every chunk is its start index, so the
uncertainty does not depend on the number of processes.
"""
from __future__ import annotations

import time

import numpy as np

from . import config as C
from . import core as A
from . import optics as O

IOP_VARS = ["aph_442", "adg_442", "adg_s", "bbp_442", "bbp_s"]


def iops_giop(aph442, adg442, adg_s, bbp442, bbp_s, wl=None):
    """a(λ), bb(λ) from the PACE GIOP retrievals: adg(λ) = adg(442)·exp(−S(λ−442)), bbp(λ) = bbp(442)·(442/λ)^η (GIOP's
    own per-pixel S and η), aph(λ) = HOPE shape (Lee et al. 1999) scaled by aph(442)."""
    T = O.tables(wl)
    wlv = T["wl"]
    aph = O.aph_spectrum(aph442, wlv)
    adg = np.asarray(adg442, float)[:, None] * np.exp(-np.asarray(adg_s, float)[:, None] * (wlv - 442.0))
    bbp = np.asarray(bbp442, float)[:, None] * (442.0 / wlv) ** np.asarray(bbp_s, float)[:, None]
    return dict(a=T["aw"] + aph + adg, bb=T["bbw"] + bbp, aph443=np.asarray(aph442, float))


def valid_mask(inp: dict):
    ok = np.isfinite(inp["par"]) & (inp["par"] > 0)
    for k in IOP_VARS:
        ok &= np.isfinite(inp[k])
    return ok & (inp["aph_442"] > 0) & (inp["bbp_442"] > 0) & (inp["adg_442"] >= 0)


def optics(ch: dict, theta):
    """aph(443), Kd(λ) on 400–700 nm and Zeu for a chunk of pixels."""
    I = iops_giop(ch["aph_442"], ch["adg_442"], ch["adg_s"], ch["bbp_442"], ch["bbp_s"])
    kd = O.kd_lee2005(I["a"], I["bb"], theta)
    i490 = int(np.argmin(np.abs(O.tables()["wl"] - 490)))
    zeu = O.zeu_lee2007(I["a"][:, i490], I["bb"][:, i490], theta)
    zeu = np.where(np.isfinite(zeu) & (zeu > 2), zeu, O.zeu_from_kd(kd))     # Lee 2007, fallback 1 % PAR depth from Kd(λ)
    return I["aph443"], kd, zeu


def _worker(args):
    (ch, theta, phi, kphi, cv, n_mc, seed, form, diel, mc, b_zeta, c_kphi) = args
    aph443, kd, zeu = optics(ch, theta)
    good = np.isfinite(aph443) & (aph443 > 0) & np.isfinite(zeu) & np.all(np.isfinite(kd), -1)
    n = aph443.size
    res = {k: np.full(n, np.nan, np.float32) for k in ("npp", "npp_unc", "zeu", "eabs", "aph443")}
    if not good.any():
        return res
    g = np.flatnonzero(good)
    res["aph443"][g] = aph443[g]
    z, PARz, Eabs = A.light_profiles(ch["par"][g], aph443[g], kd[g], zeu[g])
    res["zeu"][g] = zeu[g]
    res["eabs"][g] = A._TRAPZ(Eabs, z, axis=1)
    res["npp"][g] = A.npp_from_profiles(z, PARz, Eabs, phi[g], kphi[g], form=form, diel=diel, b_zeta=b_zeta, c_kphi=c_kphi)
    if n_mc:
        _, sd = A.npp_monte_carlo(z, PARz, Eabs, phi[g], kphi[g], phi_m_cv=cv[g], k_phi_cv=mc["k_phi_cv"], rel_par=mc["rel_par"],
                                  rel_aph=mc["rel_aph"], n_member=n_mc, seed=seed, form=form, diel=diel, b_zeta=b_zeta,
                                  c_kphi=c_kphi)
        res["npp_unc"][g] = sd
    return res


def run_abpm(inp: dict, phi: dict, doy, *, n_mc: int = 0, chunk: int = 20000, n_workers: int = 1, form: str | None = None,
             diel: bool | None = None, b_zeta: float | None = None, c_kphi: float | None = None, mc: dict | None = None,
             progress: bool = False):
    """AbPM NPP (mg C m⁻² d⁻¹) for every valid pixel of 2-D input fields.

    inp  dict with ``lat`` (1-D) and 2-D ``par`` (mol photons m⁻² d⁻¹), ``aph_442``, ``adg_442``, ``adg_s``, ``bbp_442``, ``bbp_s``
    phi  dict with 2-D ``phi_m`` (surface φm0), ``phi_m_unc`` (SD of ln φm) and ``k_phi`` (surface Kφ0) (:func:`abpm.phim.phi_on_grid`)
    doy  day of year for the noon solar zenith angle (scalar, or 1-D per latitude row)
    Settings left as None take the production values (exponential light response, diel integration, b_zeta = 0.395,
    c_kphi = −0.762).
    Returns (fields, info): 2-D ``npp``, ``npp_unc`` (if n_mc), ``zeu``, ``eabs``, ``aph443``.

    Keep ``chunk`` = 20000 to reproduce the production Monte-Carlo layer exactly (seeds are the chunk start indices)."""
    S = C.settings()
    form = S["LIGHT_RESPONSE"] if form is None else form
    diel = S["DIEL"] if diel is None else diel
    b_zeta = float(S.get("PHI_DEPTH_B", 0.0)) if b_zeta is None else float(b_zeta)
    c_kphi = float(S.get("KPHI_DEPTH_C", 0.0)) if c_kphi is None else float(c_kphi)
    mc = dict(k_phi_cv=S["KPHI_CV"], rel_par=S["REL_PAR"], rel_aph=S["REL_APH"]) | (mc or {})
    shape = inp["par"].shape
    valid = valid_mask(inp) & np.isfinite(phi["phi_m"]) & np.isfinite(phi["k_phi"])
    idx = np.flatnonzero(valid)
    lat2 = np.broadcast_to(np.asarray(inp["lat"], float)[:, None], shape).ravel()
    doy2 = np.broadcast_to(np.asarray(doy, float).reshape(-1, 1) if np.ndim(doy) else np.asarray(doy, float), shape).ravel()
    flat = lambda a: np.asarray(a).ravel()
    cv_all = np.sqrt(np.expm1(flat(phi["phi_m_unc"]).astype(float) ** 2))

    def jobs(n_mc_job: int):
        for c0 in range(0, idx.size, chunk):
            e = idx[c0:c0 + chunk]
            ch = {"par": flat(inp["par"])[e].astype(float), **{k: flat(inp[k])[e] for k in IOP_VARS}}
            th = O.noon_zenith_deg(lat2[e], doy2[e])
            yield e, (ch, th, flat(phi["phi_m"])[e].astype(float), flat(phi["k_phi"])[e].astype(float), cv_all[e],
                      n_mc_job, int(c0), form, diel, mc, b_zeta, c_kphi)

    out = {k: np.full(int(np.prod(shape)), np.nan, np.float32) for k in ("npp", "npp_unc", "zeu", "eabs", "aph443")}
    info = dict(n_pixels=int(idx.size), form=form, diel=diel, b_zeta=b_zeta, c_kphi=c_kphi)

    def run(n_mc_job: int):
        t0 = time.perf_counter()
        it = list(jobs(n_mc_job))
        if n_workers > 1 and len(it) > 1:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing as mp
            ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
            with ProcessPoolExecutor(n_workers, mp_context=ctx) as ex:
                results = list(ex.map(_worker, [a for _, a in it], chunksize=1))
        else:
            results = []
            for k, (_, a) in enumerate(it):
                results.append(_worker(a))
                if progress:
                    print(f"\r  chunk {k + 1}/{len(it)}", end="", flush=True)
            if progress and it:
                print()
        for (e, _), r in zip(it, results):
            if n_mc_job:
                out["npp_unc"][e] = r["npp_unc"]
            else:
                for k in ("npp", "zeu", "eabs", "aph443"):
                    out[k][e] = r[k]
        return time.perf_counter() - t0

    info["seconds"] = run(0)
    if n_mc:
        info["seconds_mc"] = run(n_mc)
    fields = {k: v.reshape(shape) for k, v in out.items() if n_mc or k != "npp_unc"}
    return fields, info
