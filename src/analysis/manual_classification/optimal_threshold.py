"""
CLI example:
python src/analysis/manual_classification/threshold_optimization_full_period.py --t_min 12 --t_max 27 --t_step 0.5 --make_fig

Outputs:
- outputs/tables/threshold_sweep_full_period/full_period_sweep_metrics.csv
    Balanced accuracy and confusion components for each threshold (C3 vs C4 endpoints only)

- outputs/tables/threshold_sweep_full_period/full_period_mixed_forcing.csv
    Percentage of Mixed sites predicted as C4 at each threshold

- outputs/tables/threshold_sweep_full_period/full_period_best_threshold.csv
    Single best threshold over the full dataset

- outputs/figures/threshold_sweep_full_period/fig_full_period_balacc_vs_threshold.png
    Balanced accuracy as a function of threshold
"""

from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


IN_CSV_DEFAULT = Path("outputs/sites/100dom_site_climate_model_table.csv")
OUT_TABLE_DIR_DEFAULT = Path("outputs/tables/threshold_sweep_full_period")
OUT_FIG_DIR_DEFAULT = Path("outputs/figures/threshold_sweep_full_period")


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, int, int, int, int]:
    # Positive class = C4
    tp = int(np.sum((y_true == "C4") & (y_pred == "C4")))
    fn = int(np.sum((y_true == "C4") & (y_pred == "C3")))
    tn = int(np.sum((y_true == "C3") & (y_pred == "C3")))
    fp = int(np.sum((y_true == "C3") & (y_pred == "C4")))

    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    tnr = tn / (tn + fp) if (tn + fp) else np.nan
    balacc = float(np.nanmean([tpr, tnr]))

    return balacc, tpr, tnr, tp, fn, tn, fp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=Path, default=IN_CSV_DEFAULT)
    ap.add_argument("--out_table_dir", type=Path, default=OUT_TABLE_DIR_DEFAULT)
    ap.add_argument("--out_fig_dir", type=Path, default=OUT_FIG_DIR_DEFAULT)

    ap.add_argument("--t_min", type=float, default=12.0)
    ap.add_argument("--t_max", type=float, default=27.0)
    ap.add_argument("--t_step", type=float, default=0.5)

    ap.add_argument("--endpoint_labels", nargs="+", default=["C3", "C4"])
    ap.add_argument("--mixed_label", type=str, default="Mixed")

    ap.add_argument(
        "--tie_break",
        type=str,
        choices=["lower", "higher"],
        default="lower",
        help="If multiple thresholds share the same max balanced accuracy, choose the lower or higher threshold.",
    )
    ap.add_argument("--make_fig", action="store_true")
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
    df["t2m_hottest_month_c"] = pd.to_numeric(df["t2m_hottest_month_c"], errors="coerce")
    df = df.dropna(subset=["t2m_hottest_month_c"]).copy()

    thresholds = np.round(np.arange(args.t_min, args.t_max + 1e-9, args.t_step), 3)

    # Endpoint analysis: only C3 vs C4 are used to compute balanced accuracy
    dep = df[df["photo_pathway"].isin(args.endpoint_labels)].copy()
    if dep.empty:
        raise ValueError("No endpoint rows found after filtering to endpoint_labels.")

    y_true = dep["photo_pathway"].to_numpy()
    x = dep["t2m_hottest_month_c"].to_numpy(dtype=float)

    n_c3 = int(np.sum(y_true == "C3"))
    n_c4 = int(np.sum(y_true == "C4"))

    # Mixed forcing diagnostic
    dmix = df[df["photo_pathway"] == args.mixed_label].copy()
    x_mix = dmix["t2m_hottest_month_c"].to_numpy(dtype=float)

    metric_rows = []
    mixed_rows = []

    for T in thresholds:
        y_pred = np.where(x >= T, "C4", "C3")
        balacc, tpr, tnr, tp, fn, tn, fp = balanced_accuracy(y_true, y_pred)

        metric_rows.append({
            "threshold_c": float(T),
            "balanced_accuracy": balacc,
            "tpr_c4": tpr,
            "tnr_c3": tnr,
            "tp_c4": tp,
            "fn_c4": fn,
            "tn_c3": tn,
            "fp_c3": fp,
            "n_c3": n_c3,
            "n_c4": n_c4,
            "n_total_endpoints": int(len(dep)),
        })

        pct_mixed_c4 = float(np.mean(x_mix >= T) * 100.0) if len(x_mix) > 0 else np.nan
        mixed_rows.append({
            "threshold_c": float(T),
            "pct_mixed_pred_c4": pct_mixed_c4,
            "n_mixed": int(len(x_mix)),
        })

    metrics = pd.DataFrame(metric_rows)
    mixed = pd.DataFrame(mixed_rows)

    metrics_path = args.out_table_dir / "full_period_sweep_metrics.csv"
    mixed_path = args.out_table_dir / "full_period_mixed_forcing.csv"
    metrics.to_csv(metrics_path, index=False)
    mixed.to_csv(mixed_path, index=False)

    print(f"[OK] Wrote: {metrics_path}")
    print(f"[OK] Wrote: {mixed_path}")

    # Choose the best threshold by max balanced accuracy
    max_balacc = metrics["balanced_accuracy"].max()
    best_candidates = metrics[np.isclose(metrics["balanced_accuracy"], max_balacc)].copy()

    if args.tie_break == "lower":
        best = best_candidates.sort_values("threshold_c", ascending=True).iloc[0].copy()
    else:
        best = best_candidates.sort_values("threshold_c", ascending=False).iloc[0].copy()

    best_path = args.out_table_dir / "full_period_best_threshold.csv"
    pd.DataFrame([best]).to_csv(best_path, index=False)
    print(f"[OK] Wrote: {best_path}")

    print("\nFull-period optimal threshold:")
    print(
        f"  T* = {best['threshold_c']:.3f} °C, "
        f"balanced_accuracy = {best['balanced_accuracy']:.3f}, "
        f"TPR_C4 = {best['tpr_c4']:.3f}, "
        f"TNR_C3 = {best['tnr_c3']:.3f}, "
        f"n_C3 = {int(best['n_c3'])}, "
        f"n_C4 = {int(best['n_c4'])}"
    )

    if not args.make_fig:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(metrics["threshold_c"], metrics["balanced_accuracy"], marker="o", linewidth=1.3)
    ax.axvline(best["threshold_c"], linestyle="--", linewidth=1.0)
    ax.scatter([best["threshold_c"]], [best["balanced_accuracy"]], zorder=3)

    ax.set_title("Balanced Accuracy vs Threshold (Full 30-year Period)")
    ax.set_xlabel("Threshold (°C)")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0.0, 1.0)

    ax.text(
        best["threshold_c"],
        best["balanced_accuracy"] + 0.03,
        f"T* = {best['threshold_c']:.1f}°C\nBA = {best['balanced_accuracy']:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

    fig.tight_layout()
    out_fig = args.out_fig_dir / "fig_full_period_balacc_vs_threshold.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Wrote: {out_fig}")


if __name__ == "__main__":
    main()