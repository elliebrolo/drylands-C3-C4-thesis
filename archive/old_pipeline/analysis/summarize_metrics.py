# analysis/summarize_metrics.py
import os
import pandas as pd

OUT_DIR = "./output"
METRICS_PATH = os.path.join(OUT_DIR, "site_metrics.csv")
PEAKS_PATH   = os.path.join(OUT_DIR, "site_peaks.csv")

# Metrics we’ll summarize if they exist in the file
NUMERIC_COL_CANDIDATES = [
    "greenup_duration_days",
    "transition_50_doy",
    "gcc_norm_amplitude",
    "MAT",
    "MAP",
]

def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten a MultiIndex column frame into name_stat columns."""
    df = df.copy()
    df.columns = ["_".join([c for c in col if c]).strip("_") if isinstance(col, tuple) else col
                  for col in df.columns]
    return df

def summarize_site_metrics():
    if not os.path.exists(METRICS_PATH):
        print("No site_metrics.csv found — nothing to summarize.")
        return None

    df = pd.read_csv(METRICS_PATH)
    if df.empty:
        print("site_metrics.csv is empty.")
        return None

    # Choose only numeric columns that actually exist
    numeric_cols = [c for c in NUMERIC_COL_CANDIDATES if c in df.columns]
    if not numeric_cols:
        print("No numeric metric columns found to summarize.")
        return None

    # Basic per-group counts
    counts = (
        df.groupby("Photosynthetic_Type")
          .agg(n_sites=("site", "nunique"),
               n_rows=("site", "size"),
               n_with_transitions=("transitions_available", lambda s: int(s.fillna(False).sum()))
          )
    )

    # Means / stds / medians per group
    agg = {}
    for c in numeric_cols:
        agg[c] = ["mean", "std", "median"]
    stats = df.groupby("Photosynthetic_Type")[numeric_cols].agg(agg)

    # Flatten and round for readability
    stats = flatten_columns(stats).round(2)

    # Merge counts + stats
    summary = counts.join(stats, how="outer").reset_index()

    # Save
    out_path = os.path.join(OUT_DIR, "group_metric_summary.csv")
    summary.to_csv(out_path, index=False)
    print(f"✓ Wrote {out_path}")

    # Also write separate simple tables if you like
    means = df.groupby("Photosynthetic_Type")[numeric_cols].mean().round(2)
    stds  = df.groupby("Photosynthetic_Type")[numeric_cols].std().round(2)
    means.to_csv(os.path.join(OUT_DIR, "group_metric_means.csv"))
    stds.to_csv(os.path.join(OUT_DIR, "group_metric_stds.csv"))
    print("✓ Wrote group_metric_means.csv and group_metric_stds.csv")

    return summary

def summarize_peaks():
    """Optional: summarize timing using site_peaks.csv if present."""
    if not os.path.exists(PEAKS_PATH):
        print("No site_peaks.csv found — skipping peak summaries.")
        return None

    pk = pd.read_csv(PEAKS_PATH, parse_dates=["peak_date"], infer_datetime_format=True)
    if pk.empty:
        print("site_peaks.csv is empty.")
        return None

    # Latest peak per (site, year)
    latest = (
        pk.sort_values(["site", "year", "peak_doy"])
          .groupby(["site", "year"], as_index=False)
          .tail(1)
    )

    # Peaks per (site, year) count (intensity of multi-peak behavior)
    peak_counts = (
        pk.groupby(["site", "year"]).size()
          .rename("peaks_per_site_year").reset_index()
    )
    latest = latest.merge(peak_counts, on=["site", "year"], how="left")

    # Group by Photosynthetic_Type
    num_cols = ["peak_doy", "peaks_per_site_year", "MAT", "MAP"]
    num_cols = [c for c in num_cols if c in latest.columns]
    agg = {c: ["mean", "std", "median"] for c in num_cols}

    peak_summary = latest.groupby("Photosynthetic_Type")[num_cols].agg(agg)
    peak_summary = flatten_columns(peak_summary).round(2).reset_index()

    out_path = os.path.join(OUT_DIR, "group_peak_summary.csv")
    peak_summary.to_csv(out_path, index=False)
    print(f"✓ Wrote {out_path}")

    return peak_summary

def main():
    print("Summarizing site metrics…")
    summarize_site_metrics()
    print("Summarizing peaks…")
    summarize_peaks()
    print("Done.")

if __name__ == "__main__":
    main()
