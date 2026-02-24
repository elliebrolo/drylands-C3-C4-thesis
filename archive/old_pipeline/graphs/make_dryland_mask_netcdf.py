#!/usr/bin/env python3
"""
make_dryland_mask_netcdf.py

Build a 0.5-degree global dryland mask from CGIAR-CSI AI v3 annual GeoTIFF.

Aligned to Pervin et al. (WNA_GPP_maps.py):
  - Downscale 30-arcsec AI to 0.5° (360x720) using 60x60 block mean
  - Drylands defined as 0.05 <= AI <= 0.5 (arid + semi-arid)

Input:
  data/raw/ai_v3_yr.tif

Output:
  output/global_dryland_regions/dryland_masks.nc
"""

import os
import numpy as np
import xarray as xr
import rasterio


def block_mean_2d(arr: np.ndarray, block_h: int, block_w: int) -> np.ndarray:
    """
    Compute block means over (block_h x block_w) non-overlapping blocks.
    Assumes arr shape is divisible by block sizes.
    """
    h, w = arr.shape
    if h % block_h != 0 or w % block_w != 0:
        raise ValueError(f"Array shape {arr.shape} not divisible by block size {(block_h, block_w)}")
    arr_rs = arr.reshape(h // block_h, block_h, w // block_w, block_w)
    return np.nanmean(arr_rs, axis=(1, 3))


def main():
    ai_tif = "data/raw/ai_v3_yr.tif"
    out_nc = "output/global_dryland_regions/dryland_masks.nc"

    # Pervin et al. dryland definition
    ai_min = 0.05
    ai_max = 0.5

    if not os.path.exists(ai_tif):
        raise FileNotFoundError(f"Cannot find: {ai_tif}")

    os.makedirs(os.path.dirname(out_nc), exist_ok=True)

    with rasterio.open(ai_tif) as src:
        ai_raw = src.read(1).astype("float32")
        nodata = src.nodata
        transform = src.transform
        width, height = src.width, src.height

        if nodata is not None:
            ai_raw = np.where(ai_raw == nodata, np.nan, ai_raw)

        # Unscale: AI stored as AI*10000
        ai_30as = ai_raw / 10000.0

        # Downscale 30-arcsec -> 0.5° by 60x60 block mean (Pervin et al.)
        # 30 arc-sec = 0.008333..., so 60 pixels = 0.5°
        ai_05deg = block_mean_2d(ai_30as, block_h=60, block_w=60)  # (360, 720)

        # Build 0.5° lat/lon at pixel centers
        # Original pixel center coords
        cols = np.arange(width)
        rows = np.arange(height)
        lon_30as = transform.c + (cols + 0.5) * transform.a
        lat_30as = transform.f + (rows + 0.5) * transform.e

        # Take every 60th center, centered within each block:
        lon_05deg = lon_30as.reshape(720, 60).mean(axis=1) if width == 43200 else lon_30as[29::60]
        lat_05deg = lat_30as.reshape(360, 60).mean(axis=1) if height == 21600 else lat_30as[29::60]

    # Ensure lat ascending (common convention for xarray/regionmask)
    if lat_05deg[0] > lat_05deg[-1]:
        lat_05deg = lat_05deg[::-1]
        ai_05deg = ai_05deg[::-1, :]

    # Dryland mask: 1 where 0.05 <= AI <= 0.5, else 0
    dt = np.where(np.isfinite(ai_05deg) & (ai_05deg >= ai_min) & (ai_05deg <= ai_max), 1, 0).astype("int8")

    ds = xr.Dataset(
        data_vars=dict(
            ai=(("lat", "lon"), ai_05deg.astype("float32")),
            dt=(("lat", "lon"), dt),
        ),
        coords=dict(
            lat=("lat", lat_05deg.astype("float32")),
            lon=("lon", lon_05deg.astype("float32")),
        ),
        attrs=dict(
            source="CGIAR-CSI Global Aridity Index v3 (ai_v3_yr.tif)",
            processing="Downscaled 30-arcsec to 0.5° via 60x60 block mean (Pervin et al. approach).",
            dryland_definition=f"dt=1 if {ai_min} <= AI <= {ai_max} (arid + semi-arid); dt=0 otherwise.",
            crs="EPSG:4326",
        ),
    )

    ds["ai"].attrs.update(dict(long_name="Aridity Index", units="1"))
    ds["dt"].attrs.update(dict(long_name="Dryland mask (arid+semi-arid)", units="1", values="1=dryland,0=non-dryland"))

    ds.to_netcdf(out_nc)
    print(f"Wrote: {out_nc}")
    print(ds)


if __name__ == "__main__":
    main()
