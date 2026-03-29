"""
Outputs:
- outputs/tables/threshold_sweep/02_flip_counts_by_site.csv: flip count and transition thresholds per site
- outputs/tables/threshold_sweep/02_flip_summary_by_pathway.csv: summary of flip counts by pathway group
- outputs/figures/threshold_sweep/fig02_flip_rate_distribution_by_pathway.png: boxplot of flip count distribution by pathway group
"""


from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


IN_CSV_DEFAULT = Path("outputs/sites/100dom_site_climate_model_table.csv")
OUT_TABLE_DIR_DEFAULT = Path("outputs/tables/threshold_sweep")
OUT_FIG_DIR_DEFAULT = Path("outputs/figures/threshold_sweep")

PATHWAY_KEEP = ["C3", "C4", "Mixed"]


def predict_label(x: float, T: float) -> str:
    """Binary threshold rule: predict C4 if x >= T else C3."""
    return "C4" if x >= T else "C3"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=Path, default=IN_CSV_DEFAULT)
    ap.add_argument("--tmin", type=float, default=12.0)
    ap.add_argument("--tmax", type=float, default=27.0)
    ap.add_argument("--tstep", type=float, default=0.5)
    ap.add_argument("--out_table_dir", type=Path, default=OUT_TABLE_DIR_DEFAULT)
    ap.add_argument("--out_fig_dir", type=Path, default=OUT_FIG_DIR_DEFAULT)
    args = ap.parse_args()

    if not args.in_csv.exists():
        raise FileNotFoundError(f"Missing input file: {args.in_csv}")

    args.out_table_dir.mkdir(parents=True, exist_ok=True)
    args.out_fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)

    required = {"sitename", "photo_pathway", "era5_cell_id", "t2m_hottest_month_c"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    # Keep only pathways of interest
    df = df[df["photo_pathway"].isin(PATHWAY_KEEP)].copy()

    # Coerce temperature
    df["t2m_hottest_month_c"] = pd.to_numeric(df["t2m_hottest_month_c"], errors="coerce")
    df = df.dropna(subset=["t2m_hottest_month_c"])

    thresholds = np.round(np.arange(args.tmin, args.tmax + 1e-9, args.tstep), 3)

    rows = []
    for _, r in df.iterrows():
        x = float(r["t2m_hottest_month_c"])
        preds = [predict_label(x, T) for T in thresholds]

        # flips between consecutive thresholds
        n_flips = int(np.sum(np.array(preds[1:]) != np.array(preds[:-1])))

        # transition thresholds (monotone in this setup; still computed generically)
        Ts_c4 = [T for T, p in zip(thresholds, preds) if p == "C4"]
        Ts_c3 = [T for T, p in zip(thresholds, preds) if p == "C3"]

        first_T_c4 = Ts_c4[0] if Ts_c4 else np.nan
        last_T_c3 = Ts_c3[-1] if Ts_c3 else np.nan

        # helpful extras for interpretation
        last_T_c4 = Ts_c4[-1] if Ts_c4 else np.nan
        first_T_c3 = Ts_c3[0] if Ts_c3 else np.nan

        rows.append({
            "sitename": r["sitename"],
            "photo_pathway": r["photo_pathway"],
            "era5_cell_id": r["era5_cell_id"],
            "t2m_hottest_month_c": x,
            "n_flips": n_flips,
            "first_T_c4": first_T_c4,
            "last_T_c3": last_T_c3,
            "last_T_c4": last_T_c4,
            "first_T_c3": first_T_c3,
        })

    out_by_site = pd.DataFrame(rows)
    out_path1 = args.out_table_dir / "02_flip_counts_by_site.csv"
    out_by_site.to_csv(out_path1, index=False)

    # Summary by pathway
    summary = (
        out_by_site
        .groupby("photo_pathway", as_index=False)
        .agg(
            n_sites=("sitename", "nunique"),
            pct_flip_any=("n_flips", lambda x: 100.0 * (x > 0).mean()),
            mean_flips=("n_flips", "mean"),
            median_flips=("n_flips", "median"),
        )
    )

    out_path2 = args.out_table_dir / "02_flip_summary_by_pathway.csv"
    summary.to_csv(out_path2, index=False)

    # Figure: distribution of n_flips by pathway (boxplot)
    order = PATHWAY_KEEP
    data = [out_by_site.loc[out_by_site["photo_pathway"] == g, "n_flips"].to_numpy() for g in order]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bp = ax.boxplot(
        data,
        labels=[
            f"{g} (n={out_by_site.loc[out_by_site['photo_pathway']==g,'sitename'].nunique()})"
            for g in order
        ],
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.3},
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )
    for patch in bp["boxes"]:
        patch.set_alpha(0.6)

    ax.set_title("Threshold-sweep instability (flip count) by Photosynthetic Pathway Class")
    ax.set_xlabel("Photosynthetic Pathway Class (ground truth)")
    ax.set_ylabel("Number of label flips across thresholds")
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.4)

    fig.tight_layout()
    out_fig = args.out_fig_dir / "fig02_flip_rate_distribution_by_pathway.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)

    print(f"[OK] Wrote: {out_path1}")
    print(f"[OK] Wrote: {out_path2}")
    print(f"[OK] Wrote: {out_fig}")


if __name__ == "__main__":
    main()