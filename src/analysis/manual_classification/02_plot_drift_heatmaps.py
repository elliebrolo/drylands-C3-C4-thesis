"""
Outputs:
- outputs/figures/threshold_sweep/fig_balacc_heatmap_threshold_vs_window.png: heatmap of balanced accuracy across thresholds and 10-year windows
- outputs/figures/threshold_sweep/fig_balacc_timeseries_at_key_thresholds.png: line plot of balanced accuracy drift across windows at selected thresholds
"""


from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_csv", type=Path, default=Path("outputs/tables/threshold_sweep_windows/sweep_metrics_endpoints.csv"))
    ap.add_argument("--out_dir", type=Path, default=Path("outputs/figures/threshold_sweep"))
    ap.add_argument("--key_thresholds", nargs="+", type=float, default=[22.0])
    args = ap.parse_args()

    if not args.metrics_csv.exists():
        raise FileNotFoundError(f"Missing: {args.metrics_csv}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    m = pd.read_csv(args.metrics_csv)

    # Create a window label like "1996–2005"
    m["window_label"] = m["window_start"].astype(int).astype(str) + "–" + m["window_end"].astype(int).astype(str)

    # Pivot to matrix: rows=threshold, cols=window
    piv = m.pivot_table(
        index="threshold_c",
        columns="window_label",
        values="balanced_accuracy",
        aggfunc="mean",
    ).sort_index()

    # Heatmap (imshow)
    fig, ax = plt.subplots(figsize=(14, 6))
    mat = piv.to_numpy()
    im = ax.imshow(mat, aspect="auto", origin="lower")

    ax.set_title("Balanced Accuracy Across Thresholds and 10-year Windows")
    ax.set_xlabel("10-year window")
    ax.set_ylabel("Threshold (°C)")

    ax.set_yticks(np.arange(piv.shape[0]))
    ax.set_yticklabels([f"{t:.1f}" for t in piv.index])

    ax.set_xticks(np.arange(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=45, ha="right")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Balanced accuracy")

    fig.tight_layout()
    out1 = out_dir / "fig_balacc_heatmap_threshold_vs_window.png"
    fig.savefig(out1, dpi=300)
    plt.close(fig)

    # Drift lines at key thresholds
    fig, ax = plt.subplots(figsize=(12, 4))
    for T in args.key_thresholds:
        sub = m[np.isclose(m["threshold_c"], T)].sort_values(["window_start", "window_end"])
        ax.plot(sub["window_label"], sub["balanced_accuracy"], marker="o", linewidth=1.2, label=f"T={T:.1f}°C")

    ax.set_title("Temporal Drift in Balanced Accuracy at Selected Thresholds")
    ax.set_xlabel("10-year window")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    fig.tight_layout()
    out2 = out_dir / "fig_balacc_timeseries_at_key_thresholds.png"
    fig.savefig(out2, dpi=300)
    plt.close(fig)

    print(f"[OK] Wrote: {out1}")
    print(f"[OK] Wrote: {out2}")


if __name__ == "__main__":
    main()