'''
Docstring for src.preprocessing.extract_era5_monthly_climatology

This script extracts monthly climatological summaries from ERA5 temperature data for each site in our metadata.

- Output #1: site_climate_model_table.csv      
    - Site-level table with original metadata + ERA5 cell ID + climate summaries (MAT, hottest month, annual range) + 12-month climatology (average of climate statistics)

- Output #2: site_to_era5_cell.csv (diagnostic)
    - ERA5-level table showing which sites fall into each ERA5 cell, and how many unique site labels (photo_pathway) are in each cell (to flag potential label conflicts within the same cell)
'''

from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import xarray as xr


ERA5_RES = 0.25  # degrees


def lon_to_360(lon: float) -> float:
    """Convert [-180, 180] to [0, 360) to match ERA5 longitude coords."""
    return lon if lon >= 0 else lon + 360.0


def snap_to_grid_center(value: float, res: float = ERA5_RES) -> float:
    """Snap to nearest ERA5 0.25° gridpoint value (gridpoint centers)."""
    return round(value / res) * res


def make_cell_id(lat_c: float, lon_c: float) -> str:
    return f"lat{lat_c:.2f}_lon{lon_c:.2f}"


def detect_30yr_window(ds: xr.Dataset, time_name: str = "valid_time") -> tuple[str, str]:
    """Return ISO date strings for last-30-year inclusive monthly window."""
    t = pd.to_datetime(ds[time_name].values)
    end_year = int(t.max().year)
    start_year = end_year - 29
    return f"{start_year}-01-01", f"{end_year}-12-31"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5_nc", type=Path, required=True, default=Path("data/raw/era5/34b61d2905bed1d341ecea954f45ad2d.nc"), help="ERA5 NetCDF with monthly t2m")
    ap.add_argument("--metadata_csv", type=Path, default=Path("data/processed/100dom_metadata.csv"))
    ap.add_argument("--out_climate_dir", type=Path, default=Path("outputs/sites"))
    ap.add_argument("--time_name", type=str, default="valid_time")
    ap.add_argument("--lat_name", type=str, default="latitude")
    ap.add_argument("--lon_name", type=str, default="longitude")
    ap.add_argument("--label_col", type=str, default="photo_pathway")
    args = ap.parse_args()

    out_dir = args.out_climate_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------
    # Load metadata
    # -----------------------
    meta = pd.read_csv(args.metadata_csv)

    required = {"sitename", "lat", "lon"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"{args.metadata_csv} missing required columns: {sorted(missing)}")

    meta = meta.copy()
    meta["lon_360"] = meta["lon"].astype(float).map(lon_to_360)

    # ERA5 cell ID based on snapped gridpoint centers
    meta["era5_lat_center"] = meta["lat"].astype(float).map(lambda x: snap_to_grid_center(x, ERA5_RES))
    meta["era5_lon_center"] = meta["lon_360"].astype(float).map(lambda x: snap_to_grid_center(x, ERA5_RES))
    meta["era5_cell_id"] = meta.apply(
        lambda r: make_cell_id(r["era5_lat_center"], r["era5_lon_center"]), axis=1
    )

    # Backup + overwrite metadata.csv with new column added
    backup_path = args.metadata_csv.with_suffix(".pre_era5_backup.csv")
    if not backup_path.exists():
        meta.drop(columns=["lon_360"]).to_csv(backup_path, index=False)

    # Write updated metadata (keep lon_360 internal only; drop it)
    meta_out = meta.drop(columns=["lon_360"])
    meta_out.to_csv(args.metadata_csv, index=False)

    # -----------------------
    # site_to_era5_cell.csv (diagnostic)
    # -----------------------
    grp_cols = ["era5_cell_id", "era5_lat_center", "era5_lon_center"]
    site_to_cell = (
        meta.groupby(grp_cols, as_index=False)
        .agg(
            n_sites=("sitename", "count"),
            sites=("sitename", lambda x: ",".join(map(str, x))),
        )
    )

    # Optional: flag conflicts in site labels within same cell
    if args.label_col in meta.columns:
        label_stats = (
            meta.groupby("era5_cell_id")[args.label_col]
            .agg(
                n_unique_labels=lambda x: x.nunique(),
                labels=lambda x: ",".join(sorted(set(map(str, x)))),
            )
            .reset_index()
        )
        site_to_cell = site_to_cell.merge(label_stats, on="era5_cell_id", how="left")

    site_to_cell_path = out_dir / "site_to_era5_cell.csv"
    site_to_cell.to_csv(site_to_cell_path, index=False)

    # -----------------------
    # Load ERA5 + sample t2m at site points
    # -----------------------
    ds = xr.open_dataset(args.era5_nc)

    if "t2m" not in ds.data_vars:
        raise KeyError(f"Expected 't2m' in {args.era5_nc}. Found: {list(ds.data_vars)}")

    # Determine last 30-year window from dataset time axis
    start_iso, end_iso = detect_30yr_window(ds, time_name=args.time_name)

    t2m = ds["t2m"].sel({args.time_name: slice(start_iso, end_iso)})

    # Build vectorized indexers across "site" dimension
    site_names = meta["sitename"].astype(str).to_numpy()
    lat_da = xr.DataArray(meta["lat"].astype(float).to_numpy(), dims="site", coords={"site": site_names})
    lon_da = xr.DataArray(meta["lon_360"].astype(float).to_numpy(), dims="site", coords={"site": site_names})

    # Nearest neighbor sampling (returns DataArray dims: time x site)
    sampled = t2m.sel({args.lat_name: lat_da, args.lon_name: lon_da}, method="nearest")

    # Convert K -> C
    sampled_c = sampled - 273.15
    sampled_c.name = "t2m_c"

    # -----------------------
    # 30-year monthly climatology (12 months per site)
    # -----------------------
    # groupby month number (1..12)
    clim = sampled_c.groupby(f"{args.time_name}.month").mean(args.time_name)

    # hottest month per site (month index 1..12)
    hottest_month = clim.idxmax("month")
    hottest_month_temp = clim.max("month")
    coldest_month_temp = clim.min("month")

    # Mean annual temperature over the 12 climatological months (MAT)
    mat = clim.mean("month")

    # Temperature seasonality / range across climatological months
    annual_range = hottest_month_temp - coldest_month_temp

    # Convert to tidy pandas
    clim_df = clim.to_pandas()  # index=month, columns=site
    # Make a site-level wide table for the 12 climatology values
    clim_wide = (
        clim_df.T.rename_axis("sitename")
        .reset_index()
        .rename(columns={m: f"t2m_clim_m{int(m):02d}_c" for m in clim_df.index})
    )

    summary_df = pd.DataFrame(
        {
            "sitename": site_names,
            "MAT_c": mat.to_pandas().values,
            "hottest_month": hottest_month.to_pandas().values.astype(int),
            "t2m_hottest_month_c": hottest_month_temp.to_pandas().values,
            "t2m_coldest_month_c": coldest_month_temp.to_pandas().values,
            "t2m_annual_range_c": annual_range.to_pandas().values,
            "clim_start": start_iso,
            "clim_end": end_iso,
        }
    )

    # -----------------------
    # “Statistical modelling” file (practical, thesis-appropriate)
    # -----------------------
    # Join: original metadata + era5_cell_id + climate summaries + 12-month climatology
    model_df = (
        meta_out.merge(summary_df, on="sitename", how="left")
        .merge(clim_wide, on="sitename", how="left")
    )

    # Keep a clean subset that’s commonly useful for analysis/plots
    keep_cols = [
        "sitename", "lat", "lon", "era5_cell_id",
        "koeppen_geiger", "photo_pathway", "primary_veg_type", "elevation",
        "MAT_c", "hottest_month", "t2m_hottest_month_c", "t2m_coldest_month_c", "t2m_annual_range_c",
        "clim_start", "clim_end",
    ]
    # Add climatology month columns if present
    keep_cols += [c for c in model_df.columns if c.startswith("t2m_clim_m")]

    model_df_out = model_df[[c for c in keep_cols if c in model_df.columns]].copy()

    model_path = out_dir / "100dom_site_climate_model_table.csv"
    model_df_out.to_csv(model_path, index=False)

    # Optional: print a quick diagnostic
    print(f"[OK] Updated metadata with era5_cell_id: {args.metadata_csv}")
    print(f"[OK] Wrote site→cell diagnostics: {site_to_cell_path}")
    print(f"[OK] Wrote climate/model table: {model_path}")
    if "n_unique_labels" in site_to_cell.columns:
        n_conflict = int((site_to_cell["n_unique_labels"] > 1).sum())
        print(f"[info] ERA5 cells with mixed photo_pathway labels: {n_conflict}")


if __name__ == "__main__":
    main()