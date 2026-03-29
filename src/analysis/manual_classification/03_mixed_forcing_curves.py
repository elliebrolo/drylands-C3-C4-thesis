"""
Outputs: 
- outputs/tables/threshold_sweep_windows/sweep_metrics_endpoints.csv: balanced accuracy and confusion matrix components (TPR/TNR) for each threshold and 10-year window, computed on endpoint sites only (C3 vs C4)
- outputs/tables/threshold_sweep_windows/mixed_forcing.csv: percentage of Mixed sites predicted as C4 at each threshold and window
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

    required = {"sitename", "photo_pathway", "t2m_hottest_month_c"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()
    df["t2m_hottest_month_c"] = pd.to_numeric(df["t2m_hottest_month_c"], errors="coerce")
    df = df.dropna(subset=["t2m_hottest_month_c"])

    mixed = df[df["photo_pathway"] == "Mixed"].copy()
    n_mixed = mixed["sitename"].nunique()
    if n_mixed == 0:
        raise ValueError("No Mixed sites found (photo_pathway == 'Mixed').")

    x = mixed["t2m_hottest_month_c"].to_numpy(dtype=float)
    thresholds = np.round(np.arange(args.tmin, args.tmax + 1e-9, args.tstep), 3)

    rows = []
    for T in thresholds:
        pct_c4 = 100.0 * float(np.mean(x >= T))
        pct_c3 = 100.0 - pct_c4
        rows.append({
            "threshold_c": T,
            "pct_mixed_pred_c4": pct_c4,
            "pct_mixed_pred_c3": pct_c3,
            "n_mixed": int(n_mixed),
        })

    out = pd.DataFrame(rows)
    out_path = args.out_table_dir / "03_mixed_forcing_by_threshold.csv"
    out.to_csv(out_path, index=False)

    # Figure
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(out["threshold_c"], out["pct_mixed_pred_c4"], marker="o", linewidth=1.5, label="% Mixed → C4")
    ax.plot(out["threshold_c"], out["pct_mixed_pred_c3"], marker="o", linewidth=1.5, label="% Mixed → C3")

    ax.set_title(f"Proportion of Mixed Sites Assigned to C3 or C4 Across Candidate Temperature Thresholds")
    ax.set_xlabel("Threshold T (°C) on hottest-month temperature")
    ax.set_ylabel("Percentage of Mixed sites assigned (%)")
    ax.set_ylim(-2, 102)
    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.legend(frameon=False, loc="best")

    fig.tight_layout()
    out_fig = args.out_fig_dir / "fig03_mixed_forcing_curves.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)

    print(f"[OK] Wrote: {out_path}")
    print(f"[OK] Wrote: {out_fig}")


if __name__ == "__main__":
    main()