# abpm — Absorption-based Productivity Model for ocean NPP from NASA PACE OCI

Python package and tutorial notebook for the **Absorption-based Productivity Model (AbPM)** of Wu et al. (Remote Sensing of
Environment, in revision): daily depth-integrated ocean net primary production (NPP, mg C m⁻² d⁻¹) from the light absorbed
by phytoplankton,

    NPP = ∫0^Zeu ∫400^700 φ(z) · aph(λ) · E(z,λ) dλ dz,   φ(z) = φm(z) · f(PAR(z)/Kφ) · exp(−ν PAR(z))

with φm from a hierarchical model fitted to 8 393 in situ quantum-yield measurements (season × dynamic biogeochemical
province "BIOME" × ocean basin, plus SST; m5n) and Kφ = Ek × day length per BIOME and season. Version 2.1 added the
depth term φm(z) = φm0 · exp(b · min(z/Zeu, 1)), b = 0.395. Version **2.2.0** gives Kφ the matching depth term,
Kφ(z) = Kφ0 · exp(c · min(z/Zeu, 1)), c = −0.762, rebuilds the surface Kφ0 table (cells need ≥ 5 Kφ samples of their own)
and blends ln Kφ0 across BIOME boundaries like ln φm0.

The package is laid out like the GPig and SDP packages of the NASA OB.DAAC Help Hub
(https://nasa.github.io/oceandata-notebooks/): installable with pip, model files included, one tutorial notebook in the Help
Hub format (`notebooks/oci_abpm.ipynb`).

## Install

```bash
pip install git+https://github.com/JinghuiWU/abpm-npp        # or, in a copy of this folder:  pip install .
pip install "abpm[notebook]"                              # + earthaccess, matplotlib, cartopy, jupyterlab for the notebook
```

Dependencies: numpy, scipy, pandas, xarray, h5netcdf, netCDF4 (Python ≥ 3.10).

## Use

```python
import earthaccess
from abpm import L3_utils

earthaccess.login()
tspan = ("2026-07-01", "2026-07-31")
iop = earthaccess.open(earthaccess.search_data(short_name="PACE_OCI_L3M_IOP", temporal=tspan, granule_name="*.MO.IOP.*.4km.nc"))
par = earthaccess.open(earthaccess.search_data(short_name="PACE_OCI_L3M_PAR", temporal=tspan, granule_name="*.MO.PAR.*.4km.nc"))
sst = earthaccess.open(earthaccess.search_data(short_name="MODISA_L3m_SST", temporal=tspan, granule_name="*.MO.SST.sst.4km.nc"))

npp = L3_utils.estimate_npp(iop, par, sst, bbox=(-76, 32, -62, 44))          # 4 km, one region
npp025 = L3_utils.estimate_npp(iop, par, sst, coarsen=6, n_mc=30, n_workers=8)  # global 0.25° product with uncertainty
L3_utils.integrate(npp025, days=31)                                             # Pg C in the month
```

Command line, local files: `abpm-l3m IOP.nc PAR.nc SST.nc -o out.nc --coarsen 6 --n-mc 30 --workers 8`.

### Inputs

| input | NASA collection (CMR short name) | variables |
|---|---|---|
| IOP | `PACE_OCI_L3M_IOP` (GIOP) | `aph_442`, `adg_442`, `adg_s`, `bbp_442`, `bbp_s` |
| PAR | `PACE_OCI_L3M_PAR` | `par_day_planar_above` |
| SST | `MODISA_L3m_SST` (as in the AbPM product) or any regular lat/lon SST, e.g. `MUR-JPL-L4-GLOB-v4.1` | `sst` (°C) or `analysed_sst` (K) |

All three from the same period: monthly (`MO`, the AbPM product), 8-day (`8D`) or daily (`DAY`); 4 km or 0.1° grids. The
middle of the IOP granule's time coverage sets the season (which BIOMES map and Kφ table are used) and the noon solar zenith
angle. Only the window around `bbox` (plus 1° for the φm blending) is read, so regional runs from Earthdata stream a small
part of each file.

### Output layers (`xarray.Dataset`)

`npp` (mg C m⁻² d⁻¹), `npp_unc` (1σ, with `n_mc`), `phi_m` (surface φm0, mol C (mol photons)⁻¹), `phi_m_unc` (SD of ln φm),
`phi_m_source` (1 scene SST, 2 class-mean SST), `k_phi` (surface Kφ0, mol photons m⁻² d⁻¹), `biome` (1–16), `basin` (1–8), `zeu` (m),
`eabs` (light absorbed by phytoplankton 0–Zeu, mol photons m⁻² d⁻¹), `aph_443` (m⁻¹), `par`, `sst`.

## Method

1. **Optics (GIOP).** a(λ) = a_w + a_ph + a_dg, b_b(λ) = b_bw + b_bp on 400–700 nm (5 nm): a_ph(λ) = HOPE shape (Lee et al. 1999)
   scaled by GIOP `aph_442`; a_dg(λ) = `adg_442`·exp(−S(λ−442)); b_bp(λ) = `bbp_442`·(442/λ)^η with GIOP's per-pixel S and η.
   Kd(λ) after Lee et al. (2005) at the noon solar zenith; Zeu after Lee et al. (2007) (fallback: 1 % PAR depth from Kd(λ)).
2. **Light.** E(z,λ) = 0.95 · PAR · Es(λ) · exp(−Kd(λ) z) on 100 depth nodes from 0 to Zeu.
3. **φm and Kφ.** The pixel's 0.25° cell gives its BIOME (dynamic O-BGC BIOMES of the season) and basin; m5n predicts ln φm0
   and its predictive SD with the scene SST (SST gaps at 4 km: the 0.25° block-mean SST; no SST: the class mean SST); ln φm0
   is blended across class boundaries (Gaussian, σ = 0.25°) and clipped to 0.001–0.125. Kφ0 is the BIOME × season table
   value, its logarithm blended with the same kernel.
4. **NPP.** φ(z) = φm(z) · f(PAR(z)/Kφ(z)) · exp(−0.01 · PAR(z)) with φm(z) = φm0 · exp(b · min(z/Zeu, 1)),
   Kφ(z) = Kφ0 · exp(c · min(z/Zeu, 1)) and f = (1 − e⁻ˣ)/x averaged over a half-sine day; NPP = ∫∫ φ · a_ph · E dλ dz.

**Kφ (v2.2).** Kφ = Ek × day length, where Ek = P^B_m/α^B comes from in situ P–E experiments (MAPPS / BICEP; mostly fitted
with Platt et al. 1980, the form whose light response is (1 − e⁻ˣ)/x), and the day length is that of each sample. Within
profiles, phytoplankton acclimate to the light at their depth: Ek falls (P^B_m down, α^B up) and φm rises. Fitted like b
(class model + ζ, ζ = z/Zeu capped at 1, P–E samples with a valid Kφ), the Kφ slope is c = −0.762 (project-grouped CV
folds −0.80 to −0.73), so Kφ at Zeu is 0.47 × the surface value. The table holds the surface value Kφ0: every P–E sample
≤ 10 m is normalised to ζ = 0 (ln Kφ0 = ln Kφ − c·ζ), BIOME × season medians are shrunk toward the global median with
weight n_years / (n_years + 2) (years of the Kφ samples), and cells with < 5 Kφ samples are filled from the BIOMES of the
same season closest in (SST, PAR, Zno3) (inverse-distance weighting). In 10-fold project-grouped cross-validation of
ln Kφ, the depth term raises R² from −0.10 to 0.17 (below 0.5 Zeu: from −0.60 to 0.04; bias +0.50 → 0.00).
5. **Uncertainty (optional).** `n_mc` log-normal Monte-Carlo members of φm (its predictive CV), Kφ (30 %), PAR (10 %) and
   a_ph (35 %) → `npp_unc`. Chunks of 20 000 pixels are seeded with their start index (results independent of `n_workers`).

## Verification

* v2.1.0: at 0.25° (`coarsen=6`) on the July 2026 monthly granules, every NPP pixel was **bit-identical** to the production
  code (`pacelib` of AbPM_PACE_monthly v2.1): 483 045 valid pixels, maximum relative difference 0; global 3.92 Pg C in the month.
* v2.2.0: the blended Kφ0 maps equal those of the validation script (`AbPM_validation/kphi_v22.py`) to < 5 × 10⁻⁷, and
  the NPP integral reproduces the script at the in situ match-ups to machine precision. At the 15 463 in situ IPP
  match-ups (climatology), v2.1 → v2.2: median ratio 0.92 → 0.89, unbiased RMSD (log) 0.426 → 0.424, r (log) 0.372 → 0.378;
  global climatological NPP 46.5 → 44.4 Pg C yr⁻¹ (−4.6 %). Pass `c_kphi=0` for Kφ uniform with depth.
* A bounding-box run equals the same box of the global run exactly (0.25°); at 4 km φm differs from the global run by
  < 2 × 10⁻⁵ (blending at the window edge), Kφ, BIOME and basin are identical.
* `tests/test_abpm.py` checks 32 synthetic ocean pixels against an independent path through the production library
  `abpm_lib` with both depth terms written out (relative difference < 10⁻⁷), and the direction of both depth terms and of
  the Kφ blending; run `pytest tests`.

Run time on an Apple M1 Pro: a 14° × 12° box at 4 km (≈ 110 000 pixels) about 10 s on one core; the global 0.25° month
about 25 s on 4 processes (+ about 2 min for a 30-member Monte-Carlo); the global 4 km month about 8 min on 8 processes,
about 5 GB of memory.

## Package content

| path | content |
|---|---|
| `src/abpm/L3_utils.py` | `estimate_npp()` on L3m granules, `integrate()` |
| `src/abpm/model.py` | GIOP optics, chunked multi-process AbPM (`run_abpm`) |
| `src/abpm/phim.py` | m5n φm and Kφ on any regular grid |
| `src/abpm/core.py` | light field, NPP integral with the φm depth term, light response, Monte-Carlo |
| `src/abpm/optics.py` | Es(λ), HOPE aph(λ), water IOPs, QAA v6, Kd(λ), Zeu, sun geometry |
| `src/abpm/io.py` | L3m readers with bounding-box windows, block means, cell areas |
| `src/abpm/data/phi_model_m5n.json` | fitted m5n (coefficients, design columns, posterior covariance, σ², b_zeta = 0.3949) |
| `src/abpm/data/phi_kphi_table_BIOMES.csv` | surface Kφ0 per BIOME × season (`k_phi_filled`; `k_phi_n` Kφ samples, `k_phi_source`) |
| `src/abpm/data/biomes_0p25deg.nc` | seasonal BIOMES, basins and ocean mask (0.25°) |
| `src/abpm/data/abpm_settings.json` | production settings (light response, diel, Monte-Carlo CVs, depth terms `PHI_DEPTH_B` and `KPHI_DEPTH_C`, `KPHI_BLEND`) |
| `src/abpm/data/Es.mat`, `aph_para.mat`, `water_iops_PopeFry_ZHH2009.csv` | Es(λ), HOPE coefficients, pure-water IOPs |
| `notebooks/oci_abpm.ipynb` | tutorial in the OB.DAAC Help Hub format |
| `tests/` | regression test and the script that built its reference |

## References

* Wu, J. et al. An absorption-based productivity model with dynamic O-BGC BIOMES for global ocean NPP. Remote Sensing of
  Environment (in revision).
* Lee, Z. et al. (1999) HOPE a_ph shape; (2002, 2014) QAA; (2005) Kd(λ); (2007) Zeu.
* Werdell, P. J. et al. (2013) Generalized ocean color inversion model (GIOP). Applied Optics 52.
* Pope & Fry (1997) pure-water absorption; Zhang, Hu & He (2009) seawater backscattering.

Contact: Jinghui Wu, Lamont-Doherty Earth Observatory at Columbia University.

License: BSD-3-Clause (see [LICENSE](LICENSE)).
