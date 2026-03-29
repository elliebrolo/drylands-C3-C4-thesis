"""
Reports:
- window-specific optimum: threshold with maximum balanced accuracy within each 10-year window
- global optimum across windows: threshold with maximum mean balanced accuracy across all windows
Outputs:
- outputs/tables/threshold_sweep_windows/best_threshold_by_window.csv
Best threshold for each 10-year window.
- outputs/tables/threshold_sweep_windows/global_threshold_summary.csv
Mean balanced accuracy for each threshold across windows.
- outputs/tables/threshold_sweep_windows/best_global_threshold.csv

The single best threshold across windows, based on highest mean balanced accuracy.
- outputs/tables/threshold_sweep_windows/sweep_metrics_endpoints.csv: balanced accuracy and confusion matrix components (TPR/TNR) for each threshold and 10-year window, computed on endpoint sites only (C3 vs C4)
- outputs/tables/threshold_sweep_windows/mixed_forcing.csv: percentage of Mixed sites predicted as C4 at each threshold and window
"""
from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Positive class = C4
    tp = np.sum((y_true == "C4") & (y_pred == "C4"))
    fn = np.sum((y_true == "C4") & (y_pred == "C3"))
    tn = np.sum((y_true == "C3") & (y_pred == "C3"))
    fp = np.sum((y_true == "C3") & (y_pred == "C4"))

    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    tnr = tn / (tn + fp) if (tn + fp) else np.nan
    return float(np.nanmean([tpr, tnr]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in_csv",
        type=Path,
        default=Path("outputs/tables/threshold_sweep_windows/site_window_hottest_month.csv"),
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path("outputs/tables/threshold_sweep_windows"),
    )
    ap.add_argument("--t_min", type=float, default=12.0)
    ap.add_argument("--t_max", type=float, default=27.0)
    ap.add_argument("--t_step", type=float, default=0.5)
    ap.add_argument("--endpoint_labels", nargs="+", default=["C3", "C4"])
    ap.add_argument("--mixed_label", type=str, default="Mixed")
    args = ap.parse_args()

    if not args.in_csv.exists():
        raise FileNotFoundError(f"Missing: {args.in_csv}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)
    required = {"window_start", "window_end", "sitename", "photo_pathway", "t2m_hottest_month_c"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()
    df["t2m_hottest_month_c"] = pd.to_numeric(df["t2m_hottest_month_c"], errors="coerce")

    thresholds = np.round(np.arange(args.t_min, args.t_max + 1e-9, args.t_step), 3)

    metric_rows = []
    mixed_rows = []

    for (w0, w1), dwin in df.groupby(["window_start", "window_end"], sort=True):
        dwin = dwin.dropna(subset=["t2m_hottest_month_c"])

        dep = dwin[dwin["photo_pathway"].isin(args.endpoint_labels)].copy()
        y_true = dep["photo_pathway"].to_numpy()
        x = dep["t2m_hottest_month_c"].to_numpy(dtype=float)

        dmix = dwin[dwin["photo_pathway"] == args.mixed_label].copy()
        x_mix = dmix["t2m_hottest_month_c"].to_numpy(dtype=float)

        for T in thresholds:
            y_pred = np.where(x >= T, "C4", "C3")

            tp = int(np.sum((y_true == "C4") & (y_pred == "C4")))
            fn = int(np.sum((y_true == "C4") & (y_pred == "C3")))
            tn = int(np.sum((y_true == "C3") & (y_pred == "C3")))
            fp = int(np.sum((y_true == "C3") & (y_pred == "C4")))

            tpr = tp / (tp + fn) if (tp + fn) else np.nan
            tnr = tn / (tn + fp) if (tn + fp) else np.nan
            balacc = balanced_accuracy(y_true, y_pred)

            metric_rows.append({
                "window_start": int(w0),
                "window_end": int(w1),
                "threshold_c": float(T),
                "balanced_accuracy": balacc,
                "tpr_c4": tpr,
                "tnr_c3": tnr,
                "n_c3": int(np.sum(y_true == "C3")),
                "n_c4": int(np.sum(y_true == "C4")),
                "n_total_endpoints": int(len(dep)),
            })

            pct_mixed_c4 = float(np.mean(x_mix >= T) * 100.0) if len(x_mix) > 0 else np.nan
            mixed_rows.append({
                "window_start": int(w0),
                "window_end": int(w1),
                "threshold_c": float(T),
                "pct_mixed_pred_c4": pct_mixed_c4,
                "n_mixed": int(len(x_mix)),
            })

    metrics = pd.DataFrame(metric_rows)
    mixed = pd.DataFrame(mixed_rows)

    metrics_path = out_dir / "sweep_metrics_endpoints.csv"
    mixed_path = out_dir / "mixed_forcing.csv"
    metrics.to_csv(metrics_path, index=False)
    mixed.to_csv(mixed_path, index=False)

    print(f"[OK] Wrote: {metrics_path}")
    print(f"[OK] Wrote: {mixed_path}")

    # -----------------------------
    # Argmax reporting: best threshold per window
    # -----------------------------
    if metrics.empty:
        raise ValueError("No metrics were computed. Check input data and endpoint labels.")

    idx_best_by_window = (
        metrics.groupby(["window_start", "window_end"])["balanced_accuracy"].idxmax()
    )
    best_by_window = (
        metrics.loc[idx_best_by_window]
        .sort_values(["window_start", "window_end"])
        .reset_index(drop=True)
        .copy()
    )

    best_by_window["window_label"] = (
        best_by_window["window_start"].astype(str) + "–" + best_by_window["window_end"].astype(str)
    )

    best_by_window_path = out_dir / "best_threshold_by_window.csv"
    best_by_window.to_csv(best_by_window_path, index=False)
    print(f"[OK] Wrote: {best_by_window_path}")

    print("\nBest threshold by 10-year window:")
    for _, row in best_by_window.iterrows():
        print(
            f"  {row['window_label']}: "
            f"T* = {row['threshold_c']:.3f} °C, "
            f"balanced_accuracy = {row['balanced_accuracy']:.3f}, "
            f"TPR_C4 = {row['tpr_c4']:.3f}, "
            f"TNR_C3 = {row['tnr_c3']:.3f}, "
            f"n = {int(row['n_total_endpoints'])}"
        )

    # -----------------------------
    # Argmax reporting: global best threshold across windows
    # defined using mean balanced accuracy across windows
    # -----------------------------
    global_summary = (
        metrics.groupby("threshold_c", as_index=False)
        .agg(
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            sd_balanced_accuracy=("balanced_accuracy", "std"),
            min_balanced_accuracy=("balanced_accuracy", "min"),
            max_balanced_accuracy=("balanced_accuracy", "max"),
            n_windows=("balanced_accuracy", "count"),
        )
        .sort_values(["mean_balanced_accuracy", "threshold_c"], ascending=[False, True])
        .reset_index(drop=True)
    )

    best_global = global_summary.iloc[0].copy()

    global_summary_path = out_dir / "global_threshold_summary.csv"
    global_summary.to_csv(global_summary_path, index=False)
    print(f"[OK] Wrote: {global_summary_path}")

    best_global_path = out_dir / "best_global_threshold.csv"
    pd.DataFrame([best_global]).to_csv(best_global_path, index=False)
    print(f"[OK] Wrote: {best_global_path}")

    print("\nGlobal best threshold across windows:")
    print(
        f"  T* = {best_global['threshold_c']:.3f} °C, "
        f"mean balanced_accuracy = {best_global['mean_balanced_accuracy']:.3f}, "
        f"sd = {0.0 if pd.isna(best_global['sd_balanced_accuracy']) else best_global['sd_balanced_accuracy']:.3f}, "
        f"range = [{best_global['min_balanced_accuracy']:.3f}, {best_global['max_balanced_accuracy']:.3f}], "
        f"windows = {int(best_global['n_windows'])}"
    )


if __name__ == "__main__":
    main()