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
    ap.add_argument("--in_csv", type=Path, default=Path("outputs/tables/threshold_sweep_windows/site_window_hottest_month.csv"))
    ap.add_argument("--out_dir", type=Path, default=Path("outputs/tables/threshold_sweep_windows"))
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

    thresholds = np.round(np.arange(args.t_min, args.t_max + 1e-9, args.t_step), 3)

    metric_rows = []
    mixed_rows = []

    # loop windows
    for (w0, w1), dwin in df.groupby(["window_start", "window_end"], sort=True):
        dwin = dwin.dropna(subset=["t2m_hottest_month_c"])

        # endpoints only for accuracy metrics
        dep = dwin[dwin["photo_pathway"].isin(args.endpoint_labels)].copy()
        y_true = dep["photo_pathway"].to_numpy()
        x = dep["t2m_hottest_month_c"].to_numpy(dtype=float)

        # Mixed forcing diagnostics (computed on Mixed sites only)
        dmix = dwin[dwin["photo_pathway"] == args.mixed_label].copy()
        x_mix = dmix["t2m_hottest_month_c"].to_numpy(dtype=float)

        for T in thresholds:
            y_pred = np.where(x >= T, "C4", "C3")

            # confusion components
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
            })

            if len(x_mix) > 0:
                pct_mixed_c4 = float(np.mean(x_mix >= T) * 100.0)
            else:
                pct_mixed_c4 = np.nan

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


if __name__ == "__main__":
    main()