"""Constants, seasons and model-file locations of the AbPM package.

Every value is identical to the production package ``abpm_lib`` (AbPM_DynamicBIOMES, Wu et al.) from which this package
was extracted. The model files in ``data/`` are those of AbPM v2.2 (m5n φm of v2.1; Kφ0 table and Kφ depth term of v2.2).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("ABPM_DATA_DIR", Path(__file__).resolve().parent / "data"))
LIB_DATA_DIR = DATA_DIR                                              # Es(λ), HOPE aph shape, water IOPs
BIOMES_NC = DATA_DIR / "biomes_0p25deg.nc"                          # seasonal BIOMES, basins, ocean mask (0.25°)
KPHI_CSV = DATA_DIR / "phi_kphi_table_BIOMES.csv"                    # Kφ per BIOME × season
PHI_MODEL_JSON = DATA_DIR / "phi_model_m5n.json"                     # fitted m5n φm model (with the depth term b_zeta)
SETTINGS_JSON = DATA_DIR / "abpm_settings.json"                      # production light response and Monte-Carlo settings

# ----------------------------------------------------------------------------
# Seasons — NASA OB.DAAC seasonal climatology periods (calendar seasons, not hemisphere-flipped)
# ----------------------------------------------------------------------------
SEASONS = ["Spring", "Summer", "Autumn", "Winter"]
SEASON_ID = {s: i + 1 for i, s in enumerate(SEASONS)}


def season_from_doy(doy):
    """Spring = DOY 80–171, Summer = 172–263, Autumn = 264–354, Winter = 355–366 and 1–79. Returns 1..4."""
    d = np.asarray(doy, dtype=float)
    out = np.full(d.shape, np.nan)
    out[(d >= 80) & (d <= 171)] = 1
    out[(d >= 172) & (d <= 263)] = 2
    out[(d >= 264) & (d <= 354)] = 3
    out[(d >= 355) | ((d >= 1) & (d <= 79))] = 4
    return out


def season_name(doy) -> str:
    """Name of the NASA climatological season containing day of year ``doy``."""
    return SEASONS[int(season_from_doy(doy)) - 1]


# ----------------------------------------------------------------------------
# Physical constants / model defaults
# ----------------------------------------------------------------------------
MOLAR_MASS_C = 12.0107            # g C mol-1
NU_PHOTOINHIBITION = 0.01         # (mol photons m-2 d-1)-1, Platt et al. (1980)
PHI_M_MAX = 0.125                 # mol C (mol photons)-1, theoretical upper limit
PHI_M_MIN = 0.001                 # small positive floor
PHI_ZETA_CAP = 1.0                # the depth term of φm saturates at z = Zeu
T_AIR_WATER = 0.95                # PAR(0+) -> PAR(0-) transmission
WL_GRID = np.arange(400.0, 700.0 + 1e-9, 5.0)   # spectral grid (nm)
N_DEPTH = 100                     # depth nodes between 0 and Zeu
GRID_025 = 0.25                   # grid of the BIOMES and of the φm model (degrees)


@lru_cache(maxsize=1)
def settings() -> dict:
    """Production settings: light response, diel integration, Monte-Carlo CVs and the depth term of φm (PHI_DEPTH_B)."""
    with open(SETTINGS_JSON) as f:
        return json.load(f)
