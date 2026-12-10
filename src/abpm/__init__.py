"""abpm — Absorption-based Productivity Model (AbPM) ocean net primary production from NASA ocean-color data.

Wu et al., An absorption-based productivity model with dynamic BIOMES: scaling in-situ quantum yields to global
satellite estimates of ocean net primary production (Remote Sensing of Environment, in revision). Python code: Jinghui Wu, Lamont-Doherty Earth Observatory at Columbia University.

    NPP = ∫0^Zeu ∫400^700 φ(z) aph(λ) E(z,λ) dλ dz,   φ(z) = φm(z) f(PAR(z)/Kφ) exp(−ν PAR(z))

Modules
-------
L3_utils  estimate_npp() on PACE OCI L3m IOP + PAR + SST granules (local or earthaccess), integrate()
model     GIOP optics → Kd(λ), Zeu → AbPM for many pixels (run_abpm)
phim      φm (fitted m5n model: season × dynamic BIOME × basin + SST) and Kφ on any regular lat/lon grid
core      light field, depth–wavelength NPP integral, light response, Monte-Carlo uncertainty
optics    Es(λ), HOPE aph(λ), water IOPs, QAA v6, Kd(λ) (Lee 2005), Zeu (Lee 2007), sun geometry
io        L3m readers (bounding-box windows), block means, cell areas
config    constants, seasons, model files
"""
__version__ = "2.2.1"

from . import config, core, io, model, optics, phim  # noqa: E402,F401
from . import L3_utils  # noqa: E402,F401
from .L3_utils import estimate_npp, integrate  # noqa: E402,F401
