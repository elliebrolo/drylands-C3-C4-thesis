#!/usr/bin/env python3
"""
export_dryland_regions.py

Loop-export region-masked dryland rasters to GeoTIFF + generate validation plots.
Also optionally export standard climate regions (IPCC AR6, SREX, Giorgi) using regionmask.

Typical usage:
  python export_dryland_regions.py \
    --input /output/global_dryland_regions/dryland_masks.nc \
    --dt_var dt --lat_var lat --lon_var lon \
    --outdir /output/global_dryland_regions/region_exports \
    --export_bbox_regions \
    --export_standard_regions ar6 srex giorgi
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import rasterio
from rasterio.transform import from_origin

# Optional plotting niceties (coastlines)
try:
    import cartopy.crs as ccrs
    HAS_CARTOPY = True
except Exception:
    HAS_CARTOPY = False

# Optional standard regions
try:
    import regionmask
    HAS_REGIONMASK = True
except Exception:
    HAS_REGIONMASK = False

# Optional shapefile output
try:
    import geopandas as gpd
    from shapely.geometry import box
    HAS_GPD = True
except Exception:
    HAS_GPD = False


# -----------------------------
# Your region masks (unchanged logic)
# -----------------------------
def North_America (lat,lon,dt):
    m1 = np.ma.masked_where(lon<-125, dt )
    m2 = np.ma.masked_where(lon>-93, m1 )
    m3= np.ma.masked_where(lat<-55, m2 )
    m4= np.ma.masked_where(lat>-15, m3 )
    return m4
 
def South_America (lat,lon,dt):
    m1 = np.ma.masked_where(lon<-72, dt )
    m2 = np.ma.masked_where(lon>-35, m1 )
    m3= np.ma.masked_where(lat>55, m2 )
    m4= np.ma.masked_where(lat<3, m3 )
    return m4
def Australia (lat,lon,dt):
    m1 = np.ma.masked_where(lon<112, dt )
    m2 = np.ma.masked_where(lon>154, m1 )
    m3= np.ma.masked_where(lat>44, m2 )
    m4= np.ma.masked_where(lat<10, m3 )
    return m4
 
def Sub_Sahara (lat,lon,dt):
    m1 = np.ma.masked_where(lon<-18, dt )
    m2 = np.ma.masked_where(lon>51, m1 )
    m3= np.ma.masked_where(lat>9, m2 )
    m4= np.ma.masked_where(lat<-22, m3 )
    return m4
 
def S_Africa (lat,lon,dt):
    m1 = np.ma.masked_where(lon<11, dt )
    m2 = np.ma.masked_where(lon>51, m1 )
    m3= np.ma.masked_where(lat>35, m2 )
    m4= np.ma.masked_where(lat<9, m3 )
    return m4
 
def Euro_Asia (lat,lon,dt):
    m1 = np.ma.masked_where(lon<25, dt )
    m2 = np.ma.masked_where(lon>128, m1 )
    m3= np.ma.masked_where(lat>-22, m2 )
    m4= np.ma.masked_where(lat<-55, m3 )
    return m4


@dataclass(frozen=True)
class BBoxRegion:
    name: str
    func: Callable
    # For visual overlay / bbox shapefile (minlon, maxlon, minlat, maxlat)
    bbox: Tuple[float, float, float, float]


BBOX_REGIONS: List[BBoxRegion] = [
    BBoxRegion("North_America", North_America, (-125, -93, -55, -15)),
    BBoxRegion("South_America", South_America, (-72, -35, 3, 55)),
    BBoxRegion("Australia", Australia, (112, 154, 10, 44)),
    BBoxRegion("Sub_Sahara", Sub_Sahara, (-18, 51, -22, 9)),
    BBoxRegion("S_Africa", S_Africa, (11, 51, 9, 35)),
    BBoxRegion("Euro_Asia", Euro_Asia, (25, 128, -55, -22)),
]


def ensure_outdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_2d_latlon(lat: xr.DataArray, lon: xr.DataArray, dt: xr.DataArray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (lat2d, lon2d, dt2d) as numpy arrays with matching shape.
    Supports:
      - lat/lon as 1D coords with dt as 2D (lat, lon)
      - lat/lon as 2D grids already
    """
    dt_vals = dt.values

    lat_vals = lat.values
    lon_vals = lon.values

    # If lat/lon are 1D, mesh them
    if lat_vals.ndim == 1 and lon_vals.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon_vals, lat_vals)
        if dt_vals.shape != lat2d.shape:
            raise ValueError(f"dt shape {dt_vals.shape} does not match lat/lon mesh shape {lat2d.shape}. "
                             "Check dt dimensions ordering.")
        return lat2d, lon2d, dt_vals

    # If already 2D
    if lat_vals.ndim == 2 and lon_vals.ndim == 2:
        if dt_vals.shape != lat_vals.shape:
            raise ValueError(f"dt shape {dt_vals.shape} does not match 2D lat shape {lat_vals.shape}.")
        return lat_vals, lon_vals, dt_vals

    raise ValueError("Unsupported lat/lon dimensionality. Provide both as 1D or both as 2D.")


def compute_transform_from_latlon(lat2d: np.ndarray, lon2d: np.ndarray) -> rasterio.Affine:
    """
    Assumes a regular lat/lon grid. Computes a GeoTIFF transform in EPSG:4326.
    """
    # Estimate resolution from neighboring cells (robust to sign)
    # lat changes down rows; lon changes across cols in a standard meshgrid layout.
    dlat = float(np.nanmedian(np.abs(np.diff(lat2d[:, 0]))))
    dlon = float(np.nanmedian(np.abs(np.diff(lon2d[0, :]))))

    # Upper-left corner
    west = float(np.nanmin(lon2d))
    north = float(np.nanmax(lat2d))

    return from_origin(west, north, dlon, dlat)


def write_geotiff(path: str, data2d: np.ndarray, transform: rasterio.Affine, nodata: float = np.nan) -> None:
    h, w = data2d.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata
    ) as dst:
        dst.write(data2d.astype("float32"), 1)


def plot_validation_global(dt2d: np.ndarray, lat2d: np.ndarray, lon2d: np.ndarray,
                           bbox: Tuple[float, float, float, float],
                           out_png: str, title: str) -> None:
    """
    Global map with bbox overlay for quick validation.
    """
    minlon, maxlon, minlat, maxlat = bbox

    plt.figure(figsize=(11, 5))
    if HAS_CARTOPY:
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.coastlines(linewidth=0.5)
        ax.set_global()
        im = ax.pcolormesh(lon2d, lat2d, dt2d, transform=ccrs.PlateCarree())
        # bbox outline
        ax.plot([minlon, maxlon, maxlon, minlon, minlon],
                [minlat, minlat, maxlat, maxlat, minlat],
                transform=ccrs.PlateCarree(), linewidth=2)
        plt.title(title)
        plt.colorbar(im, ax=ax, shrink=0.75)
    else:
        # Fallback: plain lat/lon plot
        im = plt.pcolormesh(lon2d, lat2d, dt2d)
        plt.plot([minlon, maxlon, maxlon, minlon, minlon],
                 [minlat, minlat, maxlat, maxlat, minlat],
                 linewidth=2)
        plt.title(title + " (no cartopy)")
        plt.colorbar(im, shrink=0.75)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_validation_region(region2d: np.ndarray, lat2d: np.ndarray, lon2d: np.ndarray,
                           out_png: str, title: str) -> None:
    plt.figure(figsize=(7, 5))
    if HAS_CARTOPY:
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.coastlines(linewidth=0.5)
        im = ax.pcolormesh(lon2d, lat2d, region2d, transform=ccrs.PlateCarree())
        plt.title(title)
        plt.colorbar(im, ax=ax, shrink=0.75)
    else:
        im = plt.pcolormesh(lon2d, lat2d, region2d)
        plt.title(title + " (no cartopy)")
        plt.colorbar(im, shrink=0.75)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def export_bbox_shapefile(out_path: str, bbox_regions: List[BBoxRegion]) -> None:
    if not HAS_GPD:
        print("geopandas/shapely not installed; skipping bbox shapefile export.")
        return

    records = []
    for r in bbox_regions:
        minlon, maxlon, minlat, maxlat = r.bbox
        records.append({"name": r.name, "geometry": box(minlon, minlat, maxlon, maxlat)})

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    gdf.to_file(out_path)
    print(f"Wrote bbox shapefile: {out_path}")


def export_standard_regions(dt2d: np.ndarray, lat: xr.DataArray, lon: xr.DataArray,
                            outdir: str, scheme: str) -> None:
    """
    Export standard region masks (AR6/SREX/Giorgi) as GeoTIFFs.
    The output is a labeled raster with region IDs (integers). Also writes a CSV legend.
    """
    if not HAS_REGIONMASK:
        raise RuntimeError("regionmask is not available. Install regionmask to use standard regions.")

    ensure_outdir(outdir)

    if scheme == "ar6":
        regions = regionmask.defined_regions.ar6.land
        scheme_name = "AR6_land"
    elif scheme == "srex":
        regions = regionmask.defined_regions.srex
        scheme_name = "SREX"
    elif scheme == "giorgi":
        regions = regionmask.defined_regions.giorgi
        scheme_name = "Giorgi"
    else:
        raise ValueError(f"Unknown standard scheme: {scheme}")

    # regionmask expects 1D lon/lat arrays (or xarray coords)
    # If your data has 2D lon/lat grids, you should supply 1D coords instead.
    # We enforce 1D for standard masks because regionmask's defined regions are polygon-based.
    if lat.values.ndim != 1 or lon.values.ndim != 1:
        raise ValueError(
            f"For standard regions ({scheme_name}), provide 1D lat/lon coordinates in your NetCDF. "
            "If you only have 2D lon/lat, you can still export bbox regions, but standard regions need 1D coords."
        )

    mask = regions.mask(lon.values, lat.values)  # shape (lat, lon) with region numbers
    mask_np = mask.values.astype("float32")

    # Use dt's transform basis (regular grid assumed)
    lon2d, lat2d = np.meshgrid(lon.values, lat.values)
    transform = compute_transform_from_latlon(lat2d, lon2d)

    out_tif = os.path.join(outdir, f"{scheme_name}_region_ids.tif")
    write_geotiff(out_tif, mask_np, transform, nodata=np.nan)

    # Legend
    legend_path = os.path.join(outdir, f"{scheme_name}_legend.csv")
    with open(legend_path, "w", encoding="utf-8") as f:
        f.write("region_id,abbrev,name\n")
        for number, abbrev, name in zip(regions.numbers, regions.abbrevs, regions.names):
            f.write(f"{number},{abbrev},{name}\n")

    print(f"Wrote standard regions: {out_tif}")
    print(f"Wrote legend: {legend_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        default="output/global_dryland_regions/dryland_masks.nc",
        help="Path to NetCDF containing dt + lat + lon (default: output/global_dryland_regions/dryland_masks.nc)"
    )
    p.add_argument(
        "--dt_var",
        default="dt",
        help="Variable name for dryland mask (default: dt)"
    )
    p.add_argument(
        "--lat_var",
        default="lat",
        help="Variable name for latitude (default: lat)"
    )
    p.add_argument(
        "--lon_var",
        default="lon",
        help="Variable name for longitude (default: lon)"
    )
    p.add_argument(
        "--outdir",
        default="region_exports",
        help="Output directory (default: region_exports)"
    )

    p.add_argument("--export_bbox_regions", action="store_true", help="Export your bbox-based regions")
    p.add_argument("--export_standard_regions", nargs="*", default=[],
                   help="Standard region schemes to export: ar6 srex giorgi")

    p.add_argument("--make_plots", action="store_true", help="Write PNG validation plots")
    p.add_argument("--export_bbox_shapefile", action="store_true", help="Write bbox regions as a shapefile")

    args = p.parse_args()
    ensure_outdir(args.outdir)

    if not os.path.exists(args.input):
        raise FileNotFoundError(
            f"NetCDF input not found: {args.input}\n"
            f"Expected (per your setup): output/global_dryland_regions/dryland_masks.nc"
        )

    ds = xr.open_dataset(args.input)

    if args.dt_var not in ds:
        raise KeyError(f"dt_var '{args.dt_var}' not found in dataset variables: {list(ds.data_vars)}")
    if args.lat_var not in ds:
        raise KeyError(f"lat_var '{args.lat_var}' not found in dataset variables/coords.")
    if args.lon_var not in ds:
        raise KeyError(f"lon_var '{args.lon_var}' not found in dataset variables/coords.")

    dt = ds[args.dt_var]
    lat = ds[args.lat_var]
    lon = ds[args.lon_var]

    # Convert to numpy 2D grids for bbox region masking
    lat2d, lon2d, dt2d = to_2d_latlon(lat, lon, dt)

    # Ensure masked array handling
    dt_ma = np.ma.masked_invalid(dt2d)

    transform = compute_transform_from_latlon(lat2d, lon2d)

    # 1) Export bbox regions (your current definitions)
    if args.export_bbox_regions:
        bbox_outdir = os.path.join(args.outdir, "bbox_regions")
        ensure_outdir(bbox_outdir)

        for region in BBOX_REGIONS:
            masked = region.func(lat2d, lon2d, dt_ma)
            
            out2d = masked.astype("float32").filled(np.nan)
            out2d = masked.filled(np.nan)

            out_tif = os.path.join(bbox_outdir, f"{region.name}.tif")
            write_geotiff(out_tif, out2d, transform, nodata=np.nan)
            print(f"Wrote: {out_tif}")

            if args.make_plots:
                plots_dir = os.path.join(args.outdir, "validation_plots")
                ensure_outdir(plots_dir)

                global_png = os.path.join(plots_dir, f"{region.name}_global_bbox.png")
                region_png = os.path.join(plots_dir, f"{region.name}_masked_region.png")

                plot_validation_global(
                    dt2d=dt_ma.filled(np.nan),
                    lat2d=lat2d,
                    lon2d=lon2d,
                    bbox=region.bbox,
                    out_png=global_png,
                    title=f"{region.name}: bbox overlay"
                )
                plot_validation_region(
                    region2d=out2d,
                    lat2d=lat2d,
                    lon2d=lon2d,
                    out_png=region_png,
                    title=f"{region.name}: masked drylands"
                )
                print(f"Wrote plots: {global_png}, {region_png}")

        if args.export_bbox_shapefile:
            shp_path = os.path.join(bbox_outdir, "bbox_regions.shp")
            export_bbox_shapefile(shp_path, BBOX_REGIONS)

    # 2) Export standard regions (alignment with common reporting frameworks)
    if args.export_standard_regions:
        std_outdir = os.path.join(args.outdir, "standard_regions")
        ensure_outdir(std_outdir)

        for scheme in args.export_standard_regions:
            export_standard_regions(
                dt2d=dt2d,
                lat=lat,
                lon=lon,
                outdir=std_outdir,
                scheme=scheme.lower()
            )

    print("Done.")


if __name__ == "__main__":
    main()
