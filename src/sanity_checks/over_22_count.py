from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

IN_CSV = Path("outputs/sites/site_climate_model_table.csv")
OUT_SITE_CSV = Path("outputs/stats/months_gt_22c_by_site.csv")
OUT_GROUP_CSV = Path("outputs/stats/months_gt_22c_by_group_summary.csv")
OUT_SITE_CSV.parent.mkdir(parents=True, exist_ok=True)

MONTH_COLS = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
PATHWAY_KEEP = ["C3", "C4", "Mixed"]
THRESH_C = 22.0


def load_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_csv(path)

    required = {"sitename", "photo_pathway", *MONTH_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    for c in MONTH_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=MONTH_COLS)
    df = df[df["photo_pathway"].isin(PATHWAY_KEEP)].copy()
    return df


def compute_months_gt_22(df: pd.DataFrame) -> pd.DataFrame:
    temps = df[MONTH_COLS].to_numpy(dtype=float)
    counts = (temps > THRESH_C).sum(axis=1)

    out = df[["sitename", "photo_pathway"]].copy()
    out["months_gt_22c"] = counts.astype(int)
    return out


def summarize_by_group(site_counts: pd.DataFrame) -> pd.DataFrame:
    g = site_counts.groupby("photo_pathway")["months_gt_22c"]
    summary = pd.DataFrame(
        {
            "n_sites": g.size(),
            "mean_months_gt_22c": g.mean(),
            "median_months_gt_22c": g.median(),
            "min_months_gt_22c": g.min(),
            "max_months_gt_22c": g.max(),
        }
    ).reset_index()

    # nice formatting (keep numeric in csv but readable rounding)
    summary["mean_months_gt_22c"] = summary["mean_months_gt_22c"].round(2)
    return summary


def main() -> None:
    df = load_df(IN_CSV)
    site_counts = compute_months_gt_22(df)
    group_summary = summarize_by_group(site_counts)

    site_counts.to_csv(OUT_SITE_CSV, index=False)
    group_summary.to_csv(OUT_GROUP_CSV, index=False)

    print(f"[OK] Wrote per-site counts: {OUT_SITE_CSV}")
    print(f"[OK] Wrote group summary:   {OUT_GROUP_CSV}")
    print("\nGroup summary preview:")
    print(group_summary.to_string(index=False))


if __name__ == "__main__":
    main()