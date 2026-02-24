#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from datetime import date
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------
# Paths
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/visualization/this_file.py

IN_CSV = PROJECT_ROOT / "data" / "processed" / "metadata.csv"

OUT_DIR1 = PROJECT_ROOT / "outputs" / "stats"
OUT_DIR2 = PROJECT_ROOT / "outputs" / "figures"
OUT_SUMMARY = OUT_DIR1 / "temporal_coverage_summary.csv"
OUT_HIST = OUT_DIR2 / "site_record_length_histogram.png"


# ----------------------------
# Helpers
# ----------------------------
def ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def parse_bool(x) -> bool:
    if pd.isna(x):
        return False
    s = str(x).strip().lower()
    return s in {"true", "t", "1", "yes", "y"}


def years_between(d0: date, d1: date) -> float:
    # Use days / 365.25 for leap-year-aware approximation (good for reporting)
    return (d1 - d0).days / 365.25


def main() -> None:
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {IN_CSV}")

    df = pd.read_csv(IN_CSV)

    required = {"sitename", "date_start", "date_end", "active"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {IN_CSV.name}: {sorted(missing)}")

    # Parse dates
    df["date_start"] = pd.to_datetime(df["date_start"], errors="coerce").dt.date
    df["date_end"] = pd.to_datetime(df["date_end"], errors="coerce").dt.date
    df["active"] = df["active"].apply(parse_bool)

    # Handle end date for ongoing sites:
    # If active is True and date_end is missing => treat as ongoing through today.
    today = date.today()
    df["effective_end"] = df["date_end"]
    df.loc[df["active"] & df["effective_end"].isna(), "effective_end"] = today

    # Drop rows that still can’t be evaluated
    valid = df.dropna(subset=["date_start", "effective_end"]).copy()

    if len(valid) == 0:
        raise ValueError("No rows have valid date_start and date_end/effective_end after parsing.")

    # Compute duration
    valid["record_length_years"] = valid.apply(
        lambda r: years_between(r["date_start"], r["effective_end"]),
        axis=1,
    )

    # Basic sanity: remove negative durations (bad metadata)
    bad = valid[valid["record_length_years"] < 0]
    if len(bad) > 0:
        # Keep them out of stats; save for debugging
        valid = valid[valid["record_length_years"] >= 0].copy()

    # --- Metrics ---
    durations = valid["record_length_years"]

    mean_years = float(durations.mean())
    median_years = float(durations.median())
    min_years = float(durations.min())
    max_years = float(durations.max())

    q1 = float(durations.quantile(0.25))
    q3 = float(durations.quantile(0.75))

    pct_active = 100.0 * (df["active"].sum() / len(df)) if len(df) else 0.0

    earliest_start = min(d for d in valid["date_start"] if pd.notna(d))
    latest_end = max(d for d in valid["effective_end"] if pd.notna(d))

    ongoing_count = int((df["active"] & df["date_end"].isna()).sum())
    total_sites = int(len(df))
    used_sites = int(len(valid))

    # --- Save per-site durations (useful for QA and later plots) ---
    ensure_parent(OUT_SITE_DURATIONS)
    per_site = valid[[
        "sitename", "date_start", "date_end", "active", "effective_end", "record_length_years"
    ]].sort_values("record_length_years", ascending=False)
    per_site.to_csv(OUT_SITE_DURATIONS, index=False)

    # --- Save summary CSV ---
    ensure_parent(OUT_SUMMARY)
    summary = pd.DataFrame([{
        "n_sites_total": total_sites,
        "n_sites_used_for_duration_stats": used_sites,
        "mean_record_length_years": round(mean_years, 3),
        "median_record_length_years": round(median_years, 3),
        "min_record_length_years": round(min_years, 3),
        "max_record_length_years": round(max_years, 3),
        "q1_years": round(q1, 3),
        "q3_years": round(q3, 3),
        "pct_sites_active": round(pct_active, 2),
        "earliest_start_date": str(earliest_start),
        "latest_end_date_or_today_for_ongoing": str(latest_end),
        "n_active_with_missing_end_assumed_ongoing": ongoing_count,
        "today_used_for_ongoing": str(today),
    }])
    summary.to_csv(OUT_SUMMARY, index=False)

    # --- Histogram figure ---
    ensure_parent(OUT_HIST)
    plt.figure(figsize=(10, 5))
    plt.hist(durations, bins=12)  # bins can be tuned
    plt.xlabel("Record length (years)")
    plt.ylabel("Number of sites")
    plt.title("Distribution of PhenoCam site record length")
    plt.tight_layout()
    plt.savefig(OUT_HIST, dpi=300)
    plt.close()

    # --- Print human-readable report (for your Methods draft) ---
    print("\n=== Temporal coverage summary ===")
    print(f"Total sites in file: {total_sites}")
    print(f"Sites used for duration stats: {used_sites}")
    print(f"Mean record length (years):   {mean_years:.2f}")
    print(f"Median record length (years): {median_years:.2f}")
    print(f"Min / Max (years):            {min_years:.2f} / {max_years:.2f}")
    print(f"Quartiles (Q1, Q3) years:     {q1:.2f}, {q3:.2f}")
    print(f"Percent active sites:         {pct_active:.1f}%")
    print(f"Earliest start date:          {earliest_start}")
    print(f"Latest end date (or today):   {latest_end}")
    if ongoing_count > 0:
        print(f"Ongoing sites inferred (active=True & missing end): {ongoing_count} (used today={today})")

    print("\nWrote:")
    print(f"  - {OUT_SUMMARY}")
    print(f"  - {OUT_SITE_DURATIONS}")
    print(f"  - {OUT_HIST}")
    print("\nDone.\n")


if __name__ == "__main__":
    main()
