'''
Terminal Output:
[INFO] n_sites_with_midpoint = 77
[INFO] mean_transition_midpoint = 22.717532
[INFO] median_transition_midpoint = 22.750000
[INFO] min_transition_midpoint = 15.250000
[INFO] max_transition_midpoint = 26.750000

This result is biased towards C3's average because sample size is imabalanced to C3.
'''
from __future__ import annotations

from pathlib import Path
import pandas as pd


IN_CSV = Path("outputs/tables/threshold_sweep/02_flip_counts_by_site.csv")
OUT_CSV = Path("outputs/tables/threshold_sweep/02_transition_midpoints_by_site.csv")


def main() -> None:
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Missing input file: {IN_CSV}")

    df = pd.read_csv(IN_CSV)

    required = {"sitename", "last_T_c4", "first_T_c3"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["last_T_c4"] = pd.to_numeric(df["last_T_c4"], errors="coerce")
    df["first_T_c3"] = pd.to_numeric(df["first_T_c3"], errors="coerce")

    df["transition_midpoint"] = (df["last_T_c4"] + df["first_T_c3"]) / 2.0

    out_df = df[[
        "sitename",
        "photo_pathway",
        "era5_cell_id",
        "t2m_hottest_month_c",
        "n_flips",
        "last_T_c4",
        "first_T_c3",
        "transition_midpoint",
    ]].copy()

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    valid = out_df["transition_midpoint"].dropna()

    if valid.empty:
        print("[INFO] No valid transition_midpoint values could be computed.")
        print(f"[OK] Wrote: {OUT_CSV}")
        return

    print(f"[OK] Wrote: {OUT_CSV}")
    print(f"[INFO] n_sites_with_midpoint = {len(valid)}")
    print(f"[INFO] mean_transition_midpoint = {valid.mean():.6f}")
    print(f"[INFO] median_transition_midpoint = {valid.median():.6f}")
    print(f"[INFO] min_transition_midpoint = {valid.min():.6f}")
    print(f"[INFO] max_transition_midpoint = {valid.max():.6f}")


if __name__ == "__main__":
    main()