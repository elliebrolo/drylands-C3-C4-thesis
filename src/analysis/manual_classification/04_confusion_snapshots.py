"""
CLI: python src/analysis/manual_classification/04_confusion_snapshots.py --make_fig --thresholds 22 23.5 24 24.5 25
Outputs:
- outputs/tables/threshold_sweep/04_confusion_tables.csv: confusion matrix components (percent within true class) for each threshold, computed on all sites (C3, C4, Mixed)
- outputs/figures/threshold_sweep/fig04_confusion_heatmaps.png: heatmap of confusion matrix percentages for each threshold (3 true classes x 2 pred classes)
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
    return "C4" if x >= T else "C3"


def make_threshold_list(thresholds: list[float] | None, t_star: float | None) -> list[float]:
    if thresholds and len(thresholds) > 0:
        return [float(t) for t in thresholds]
    if t_star is None:
        raise ValueError("Provide either --thresholds (...) OR --t_star.")
    return [22.0, float(t_star) - 1.0, float(t_star), float(t_star) + 1.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=Path, default=IN_CSV_DEFAULT)
    ap.add_argument("--thresholds", type=float, nargs="*", default=None,
                    help="Explicit threshold list, e.g., --thresholds 22 25.5 26 26.5")
    ap.add_argument("--t_star", type=float, default=None,
                    help="If set, uses thresholds [22, t_star-1, t_star, t_star+1].")
    ap.add_argument("--out_table_dir", type=Path, default=OUT_TABLE_DIR_DEFAULT)
    ap.add_argument("--out_fig_dir", type=Path, default=OUT_FIG_DIR_DEFAULT)
    ap.add_argument("--make_fig", action="store_true", help="Also output heatmap figure.")
    args = ap.parse_args()

    if not args.in_csv.exists():
        raise FileNotFoundError(f"Missing input file: {args.in_csv}")

    args.out_table_dir.mkdir(parents=True, exist_ok=True)
    args.out_fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)
    required = {"sitename", "photo_pathway", "t2m_hottest_month_c"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()
    df = df[df["photo_pathway"].isin(PATHWAY_KEEP)].copy()

    df["t2m_hottest_month_c"] = pd.to_numeric(df["t2m_hottest_month_c"], errors="coerce")
    df = df.dropna(subset=["t2m_hottest_month_c"])

    Ts = make_threshold_list(args.thresholds, args.t_star)
    Ts = [round(float(t), 3) for t in Ts]

    records = []
    for T in Ts:
        pred = df["t2m_hottest_month_c"].map(lambda x: predict_label(float(x), T))
        tmp = df[["photo_pathway"]].copy()
        tmp["pred_label"] = pred.values
        tmp["threshold_c"] = T

        # counts by (true, pred)
        ct = (
            tmp.groupby(["threshold_c", "photo_pathway", "pred_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )

        # within-true percentages
        denom = ct.groupby(["threshold_c", "photo_pathway"])["count"].transform("sum")
        ct["pct_within_true"] = 100.0 * ct["count"] / denom

        records.append(ct)

    out = pd.concat(records, ignore_index=True)
    out_path = args.out_table_dir / "04_confusion_tables.csv"
    out.to_csv(out_path, index=False)
    print(f"[OK] Wrote: {out_path}")

    if not args.make_fig:
        return

    # Heatmap-ish figure using imshow with text (3 true classes x 2 pred classes)
    true_order = ["C3", "C4", "Mixed"]
    pred_order = ["C3", "C4"]

    n = len(Ts)
    ncols = n  # force single row for clean horizontal layout
    nrows = 1

    # Smaller width per panel → tighter layout
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(3.2 * ncols + 0.6, 3.4),
    )

    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    im = None

    for i, T in enumerate(Ts):
        ax = axes[0, i]
        sub = out[out["threshold_c"] == T]

        mat = np.zeros((len(true_order), len(pred_order)), dtype=float)
        for r, true_lab in enumerate(true_order):
            for c, pred_lab in enumerate(pred_order):
                cell = sub[
                    (sub["photo_pathway"] == true_lab) &
                    (sub["pred_label"] == pred_lab)
                ]
                mat[r, c] = float(cell["pct_within_true"].iloc[0]) if len(cell) else 0.0

        im = ax.imshow(mat, aspect="equal", vmin=0, vmax=100)

        # Annotate
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                ax.text(c, r, f"{mat[r, c]:.1f}%", ha="center", va="center", fontsize=8)

        ax.set_xticks(range(len(pred_order)))
        ax.set_xticklabels(pred_order)
        ax.set_yticks(range(len(true_order)))
        ax.set_yticklabels(true_order)
        ax.set_title(f"T = {T:.1f}°C", fontsize=10)

    # Remove extra spacing manually (better control than constrained_layout)
    fig.subplots_adjust(wspace=0.25, hspace=0.1)

    # Compact shared colorbar
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
    cbar.set_label("% within true", fontsize=9)

    fig.suptitle("Confusion Snapshots Around the Optimal Threshold (% within each true class)", fontsize=12, y=1.02)

    out_fig = args.out_fig_dir / "fig04_confusion_heatmaps.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Wrote: {out_fig}")


if __name__ == "__main__":
    main()