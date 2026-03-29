"""
Create a per-site table of maximum mean monthly temperature (°C),
categorized by Photosynthetic Pathway Class (C3 / C4 / Mixed).

Input:
  outputs/sites/site_climate_model_table.csv

Output:
  outputs/stats/max_monthly_temp_by_pathway_sites.csv   (one row per site)
  outputs/stats/max_monthly_temp_by_pathway_summary.csv (group summary)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

IN_CSV = Path("outputs/sites/site_climate_model_table.csv")
OUT_DIR = Path("outputs/tables")
OUT_SITES = OUT_DIR / "max_monthly_temp_by_pathway_sites.csv"
OUT_SUMMARY = OUT_DIR / "max_monthly_temp_by_pathway_summary.csv"

MONTH_COLS = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
PATHWAY_KEEP = ["C3", "C4", "Mixed"]


def main() -> None:
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Missing input file: {IN_CSV}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN_CSV)

    required = {"sitename", "photo_pathway", *MONTH_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    # Keep only C3/C4/Mixed (drop unknown/other)
    df = df[df["photo_pathway"].isin(PATHWAY_KEEP)].copy()

    # Ensure monthly columns are numeric
    for c in MONTH_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop rows with all months missing
    df = df.dropna(subset=MONTH_COLS, how="all").copy()

    # Compute per-site max and hottest month index
    month_vals = df[MONTH_COLS].to_numpy(dtype=float)
    max_temp = np.nanmax(month_vals, axis=1)

    # argmax that respects NaNs: replace all-NaN rows already dropped above
    hottest_idx = np.nanargmax(month_vals, axis=1)  # 0..11
    hottest_month = hottest_idx + 1  # 1..12

    out_sites = pd.DataFrame(
        {
            "sitename": df["sitename"].values,
            "photo_pathway": df["photo_pathway"].values,
            "t2m_max_mean_monthly_c": max_temp,
            "t2m_hottest_month": hottest_month,
        }
    ).sort_values(["photo_pathway", "t2m_max_mean_monthly_c"], ascending=[True, False])

    out_sites.to_csv(OUT_SITES, index=False)

    # Grouped summary (optional but useful)
    summary = (
        out_sites.groupby("photo_pathway")["t2m_max_mean_monthly_c"]
        .agg(n_sites="count", mean="mean", median="median", std="std", min="min", max="max")
        .reset_index()
    )
    summary.to_csv(OUT_SUMMARY, index=False)

    print(f"[OK] Wrote per-site table: {OUT_SITES}")
    print(f"[OK] Wrote summary table:  {OUT_SUMMARY}")


if __name__ == "__main__":
    main()