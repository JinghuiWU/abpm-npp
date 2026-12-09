"""Readers of NASA Level-3 mapped (L3m) files for AbPM.

Any of these can be passed as a local path, a URL readable by xarray, or a file-like object from ``earthaccess.open``:

* PACE OCI L3m IOP (``PACE_OCI_L3M_IOP``): aph_442, adg_442, adg_s, bbp_442, bbp_s (GIOP)
* PACE OCI L3m PAR (``PACE_OCI_L3M_PAR``): par_day_planar_above
* SST: MODIS-Aqua L3m (``MODISA_L3m_SST``, variable ``sst``, °C; as in the production product) or any regular lat/lon SST
  such as GHRSST MUR L4 (``MUR-JPL-L4-GLOB-v4.1``, ``analysed_sst`` in K), regridded to the IOP grid by nearest neighbour.

Only the window around the bounding box is read (plus a margin for the φm class-boundary blending).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from . import config as C

PAR_VAR = "par_day_planar_above"
SST_VARS = ("sst", "analysed_sst", "sea_surface_temperature")


_MEMORY: dict = {}


def _in_memory(src, retries: int = 4):
    """Whole granule as an in-memory file, for servers that only stream (no HTTP range requests). Cached by path, so the
    same granule can be used in several calls; a broken download is retried on a fresh stream."""
    import io as _io
    import time
    key = getattr(src, "path", None) or getattr(src, "full_name", None) or id(src)
    if key not in _MEMORY:
        last = None
        for k in range(retries):
            try:
                f = src if k == 0 else src.fs.open(src.path, "rb")
                _MEMORY[key] = f.read()
                break
            except Exception as e:                                    # noqa: BLE001 — network errors of aiohttp / fsspec
                last = e
                time.sleep(2 * (k + 1))
        else:
            raise OSError(f"could not read {key} after {retries} attempts") from last
    return _io.BytesIO(_MEMORY[key])


def open_l3m(src) -> xr.Dataset:
    """Open one L3m granule lazily (path, URL or file-like object)."""
    if isinstance(src, (list, tuple)):
        if len(src) != 1:
            raise ValueError("pass one granule per input (got a list of %d)" % len(src))
        src = src[0]
    if hasattr(src, "seek"):                                              # file-like (earthaccess.open): h5netcdf only
        try:
            src.seek(8)                           # probe random access (seek(0) at the start always succeeds)
            src.seek(0)
        except ValueError:                        # server without range requests ("Cannot seek streaming HTTP file")
            src = _in_memory(src)
        return xr.open_dataset(src, engine="h5netcdf", decode_timedelta=False)
    try:
        return xr.open_dataset(src, engine="h5netcdf", decode_timedelta=False)
    except (OSError, ValueError):                                         # paths / URLs: netCDF4 fallback
        return xr.open_dataset(src, decode_timedelta=False)


def time_coverage(ds: xr.Dataset):
    """(start, end) timestamps of a granule from its ACDD attributes (fallback: the ``time`` coordinate)."""
    a = ds.attrs
    if "time_coverage_start" in a and "time_coverage_end" in a:
        t0, t1 = (pd.Timestamp(str(a[k])).tz_localize(None) if pd.Timestamp(str(a[k])).tzinfo else pd.Timestamp(str(a[k]))
                  for k in ("time_coverage_start", "time_coverage_end"))
        return t0, t1
    if "time" in ds.coords:
        t = pd.to_datetime(ds.time.values).min(), pd.to_datetime(ds.time.values).max()
        return t
    raise ValueError("cannot find the time coverage of the granule")


def window(bbox, margin_deg: float = 1.0):
    """Read window: ``bbox`` (lon_min, lat_min, lon_max, lat_max) expanded by ``margin_deg`` and snapped outward to the
    0.25° grid (so 0.25° block means and the φm blending equal those of the global product). None → whole globe."""
    if bbox is None:
        return None
    lo0, la0, lo1, la1 = bbox
    if lo0 >= lo1 or la0 >= la1:
        raise ValueError("bbox must be (lon_min, lat_min, lon_max, lat_max) with min < max (no dateline crossing)")
    g = C.GRID_025
    return (max(-180.0, np.floor((lo0 - margin_deg) / g) * g), max(-90.0, np.floor((la0 - margin_deg) / g) * g),
            min(180.0, np.ceil((lo1 + margin_deg) / g) * g), min(90.0, np.ceil((la1 + margin_deg) / g) * g))


def subset(ds: xr.Dataset, win):
    """Window of a dataset with 1-D ``lat``/``lon`` (either latitude order); returned with latitude decreasing."""
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    ds = ds.rename({lat_name: "lat", lon_name: "lon"}) if (lat_name, lon_name) != ("lat", "lon") else ds
    if win is not None:
        lo0, la0, lo1, la1 = win
        lat = ds.lat.values
        ds = ds.sel(lat=slice(la1, la0) if lat[0] > lat[-1] else slice(la0, la1), lon=slice(lo0, lo1))
    if ds.lat.size > 1 and ds.lat.values[0] < ds.lat.values[-1]:
        ds = ds.isel(lat=slice(None, None, -1))
    return ds


def _sst_celsius(da: xr.DataArray) -> xr.DataArray:
    da = da.squeeze(drop=True)
    if str(da.attrs.get("units", "")).lower() in ("k", "kelvin", "kelvins") or float(da.mean(skipna=True)) > 200:
        da = da - 273.15
    return da


def read_inputs(iop_src, par_src, sst_src, bbox=None, *, margin_deg: float = 1.0) -> dict:
    """IOP, PAR and SST fields on the IOP grid within the read window of ``bbox`` (numpy arrays, lat decreasing)."""
    win = window(bbox, margin_deg)
    I = subset(open_l3m(iop_src), win)
    P = subset(open_l3m(par_src), win)
    S0 = open_l3m(sst_src)
    t0, t1 = time_coverage(I)
    out = {k: I[k].values.astype(np.float32) for k in ("aph_442", "adg_442", "adg_s", "bbp_442", "bbp_s")}
    lat, lon = I.lat.values.astype(float), I.lon.values.astype(float)
    if P.lat.size != lat.size or not np.allclose(P.lat.values, lat, atol=1e-4) or not np.allclose(P.lon.values, lon, atol=1e-4):
        P = P.sel(lat=xr.DataArray(lat, dims="lat"), lon=xr.DataArray(lon, dims="lon"), method="nearest")
    out["par"] = P[PAR_VAR].values.astype(np.float32)
    var = next(v for v in SST_VARS if v in S0)
    S = subset(S0[[var]], None if win is None else (win[0] - 0.1, win[1] - 0.1, win[2] + 0.1, win[3] + 0.1))
    sst = _sst_celsius(S[var])
    if sst.lat.size == lat.size and np.allclose(sst.lat.values, lat, atol=1e-4) and np.allclose(sst.lon.values, lon, atol=1e-4):
        out["sst"] = sst.values.astype(np.float32)
    else:
        out["sst"] = sst.sel(lat=xr.DataArray(lat, dims="lat"), lon=xr.DataArray(lon, dims="lon"), method="nearest").values.astype(np.float32)
    out.update(lat=lat, lon=lon, time_coverage=(t0, t1), iop_attrs=dict(I.attrs),
               iop_name=str(I.attrs.get("product_name", "")), sst_source=str(S0.attrs.get("product_name", S0.attrs.get("id", var))))
    return out


# ----------------------------------------------------------------------------
# Grid helpers
# ----------------------------------------------------------------------------
def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    """NaN-aware f × f block average of a (lat, lon) array."""
    if f == 1:
        return a
    ny, nx = a.shape
    b = a[: ny - ny % f, : nx - nx % f].reshape(ny // f, f, nx // f, f)
    with np.errstate(invalid="ignore"):
        cnt = np.isfinite(b).sum(axis=(1, 3))
        s = np.nansum(b, axis=(1, 3))
    return (s / np.where(cnt > 0, cnt, np.nan)).astype(np.float32)


def block_factor(lat) -> int:
    """Number of grid cells per 0.25° cell (6 for the PACE 4 km grid, 1 at 0.25°; 0 if the grid does not nest)."""
    step = abs(float(lat[1] - lat[0]))
    f = int(round(C.GRID_025 / step))
    return f if f >= 1 and abs(f * step - C.GRID_025) < 1e-4 else 0      # float32 coordinates


def cell_area_m2(lat, lon):
    dlat, dlon = np.radians(abs(lat[1] - lat[0])), np.radians(abs(lon[1] - lon[0]))
    return (6371e3 ** 2) * dlat * dlon * np.cos(np.radians(lat))[:, None] * np.ones((1, len(lon)))
