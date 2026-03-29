"""
Outputs:
- outputs/tables/threshold_sweep_windows/site_window_hottest_month.csv: hottest month temperature and index for each site and 10-year window
- outputs/tables/threshold_sweep_windows/window_qc.csv: QC info on number of months available in each window (should be ~120 for 10 years of monthly data)
(ERA5 time coverage: 1940–2025 (requested 1996–2025))
"""


from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import xarray as xr


ERA5_RES = 0.25  # degrees


def lon_to_360(lon: float) -> float:
    return lon if lon >= 0 else lon + 360.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5_nc", type=Path, required=True)
    ap.add_argument("--metadata_csv", type=Path, default=Path("data/processed/100dom_metadata.csv"))
    ap.add_argument("--time_name", type=str, default="valid_time")
    ap.add_argument("--lat_name", type=str, default="latitude")
    ap.add_argument("--lon_name", type=str, default="longitude")
    ap.add_argument("--out_dir", type=Path, default=Path("outputs/tables/threshold_sweep_windows"))
    ap.add_argument("--start_year", type=int, default=1996)
    ap.add_argument("--end_year", type=int, default=2025)
    ap.add_argument("--window_years", type=int, default=10)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.metadata_csv)
    required = {"sitename", "lat", "lon", "photo_pathway"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"{args.metadata_csv} missing columns: {sorted(missing)}")

    meta = meta.copy()
    meta["sitename"] = meta["sitename"].astype(str).str.strip()
    meta["photo_pathway"] = meta["photo_pathway"].astype(str).str.strip()
    meta["lon_360"] = meta["lon"].astype(float).map(lon_to_360)

    ds = xr.open_dataset(args.era5_nc)
    if "t2m" not in ds.data_vars:
        raise KeyError(f"Expected 't2m' in {args.era5_nc}. Found: {list(ds.data_vars)}")

    # Build vectorized indexers across "site" dimension
    site_names = meta["sitename"].to_numpy()
    lat_da = xr.DataArray(meta["lat"].astype(float).to_numpy(), dims="site", coords={"site": site_names})
    lon_da = xr.DataArray(meta["lon_360"].astype(float).to_numpy(), dims="site", coords={"site": site_names})

    # Sample full series once (monthly), then slice per window (faster than re-sel each time)
    t2m = ds["t2m"].sel({args.lat_name: lat_da, args.lon_name: lon_da}, method="nearest")
    # Convert to °C
    t2m_c = (t2m - 273.15).rename("t2m_c")

    # Ensure time is datetime
    t = pd.to_datetime(t2m_c[args.time_name].values)
    min_year, max_year = int(t.min().year), int(t.max().year)

    # Clamp requested range to what exists
    start_year = max(args.start_year, min_year)
    end_year = min(args.end_year, max_year)
    win = args.window_years

    rows = []
    qc_rows = []

    for y0 in range(start_year, end_year - win + 2):  # inclusive start
        y1 = y0 + win - 1
        start_iso = f"{y0}-01-01"
        end_iso = f"{y1}-12-31"

        sliced = t2m_c.sel({args.time_name: slice(start_iso, end_iso)})

        # QC: do we have ~120 months?
        n_months = sliced.sizes.get(args.time_name, None)
        qc_rows.append({"window_start": y0, "window_end": y1, "n_months": n_months})

        # 12-month climatology within the window (mean over all Januaries, etc.)
        clim = sliced.groupby(f"{args.time_name}.month").mean(args.time_name)  # dims: month x site

        hottest_month = clim.idxmax("month")              # site
        hottest_temp = clim.max("month")                  # site
        mat = clim.mean("month")                          # site
        coldest_temp = clim.min("month")                  # site
        annual_range = hottest_temp - coldest_temp        # site

        dfw = pd.DataFrame({
            "window_start": y0,
            "window_end": y1,
            "sitename": site_names,
            "photo_pathway": meta["photo_pathway"].to_numpy(),
            "t2m_hottest_month_c": hottest_temp.to_pandas().values,
            "hottest_month": hottest_month.to_pandas().values.astype(int),
            "MAT_c": mat.to_pandas().values,
            "t2m_coldest_month_c": coldest_temp.to_pandas().values,
            "t2m_annual_range_c": annual_range.to_pandas().values,
        })

        rows.append(dfw)

    out = pd.concat(rows, ignore_index=True)
    out_path = out_dir / "site_window_hottest_month.csv"
    out.to_csv(out_path, index=False)

    qc = pd.DataFrame(qc_rows)
    qc_path = out_dir / "window_qc.csv"
    qc.to_csv(qc_path, index=False)

    print(f"[OK] Wrote: {out_path}")
    print(f"[OK] Wrote: {qc_path}")
    print(f"[info] ERA5 time coverage: {min_year}–{max_year} (requested {args.start_year}–{args.end_year})")


if __name__ == "__main__":
    main()