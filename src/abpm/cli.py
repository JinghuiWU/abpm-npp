"""Command line: AbPM NPP from local L3m granules → NetCDF.

    abpm-l3m IOP.nc PAR.nc SST.nc -o out.nc [--bbox LON0 LAT0 LON1 LAT1] [--coarsen 6] [--n-mc 30] [--workers 8]
"""
from __future__ import annotations

import argparse

from .L3_utils import estimate_npp, integrate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("iop"), ap.add_argument("par"), ap.add_argument("sst")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, default=None, metavar=("LON0", "LAT0", "LON1", "LAT1"))
    ap.add_argument("--coarsen", type=int, default=1, help="block-average factor (6 on the 4 km grid = 0.25° product)")
    ap.add_argument("--n-mc", type=int, default=0, help="Monte-Carlo members for npp_unc (production 0.25°: 30)")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    ds = estimate_npp(a.iop, a.par, a.sst, a.bbox, coarsen=a.coarsen, n_mc=a.n_mc, n_workers=a.workers)
    enc = {v: dict(zlib=True, complevel=4) for v in ds.data_vars}
    ds.to_netcdf(a.output, encoding=enc)
    print(a.output, integrate(ds))


if __name__ == "__main__":
    main()
