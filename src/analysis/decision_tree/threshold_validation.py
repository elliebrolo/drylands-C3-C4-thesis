#!/usr/bin/env python3
"""
Decision-stump (depth=1) analysis to objectively select:
- which monthly temperature variable best splits C3 vs C4
- the optimal threshold (split value)
- cross-validated performance (balanced accuracy)
- stability via bootstrap resampling

Outputs (default):
- outputs/tables/decision_tree/stump_summary.txt
- outputs/tables/decision_tree/bootstrap_thresholds.csv
- outputs/figures/decision_tree/bootstrap_threshold_hist.png
- outputs/figures/decision_tree/selected_feature_counts.png
"""

from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


MONTH_FEATURES = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
MONTH_LABELS = {
    "t2m_clim_m01_c": "Jan",
    "t2m_clim_m02_c": "Feb",
    "t2m_clim_m03_c": "Mar",
    "t2m_clim_m04_c": "Apr",
    "t2m_clim_m05_c": "May",
    "t2m_clim_m06_c": "Jun",
    "t2m_clim_m07_c": "Jul",
    "t2m_clim_m08_c": "Aug",
    "t2m_clim_m09_c": "Sep",
    "t2m_clim_m10_c": "Oct",
    "t2m_clim_m11_c": "Nov",
    "t2m_clim_m12_c": "Dec",
}


def _load_data(in_csv: Path, include_hottest: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    df = pd.read_csv(in_csv)

    if "photo_pathway" not in df.columns:
        raise ValueError("Input CSV missing required column: photo_pathway")

    # C3/C4 only for clean binary split
    df = df[df["photo_pathway"].isin(["C3", "C4"])].copy()
    if df.empty:
        raise ValueError("No rows left after filtering to C3/C4. Check photo_pathway values.")

    # Choose features
    features = MONTH_FEATURES.copy()
    if include_hottest:
        if "t2m_hottest_month_c" not in df.columns:
            raise ValueError("include_hottest=True but CSV missing: t2m_hottest_month_c")
        features.append("t2m_hottest_month_c")

    # Ensure features exist
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing feature columns: {missing}")

    # Coerce numeric, drop rows with any missing predictor
    X = df[features].apply(pd.to_numeric, errors="coerce")
    y = df["photo_pathway"].astype(str).str.strip()

    keep = ~X.isna().any(axis=1) & y.notna()
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)
    df = df.loc[keep].reset_index(drop=True)

    if len(X) < 10:
        raise ValueError(f"Too few usable rows after cleaning: {len(X)}")

    return df, X, y


def _fit_stump(
    X: pd.DataFrame,
    y: pd.Series,
    criterion: str,
    random_state: int,
) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(
        max_depth=1,
        criterion=criterion,
        random_state=random_state,
    )
    clf.fit(X, y)
    return clf


def _extract_root_split(clf: DecisionTreeClassifier, feature_names: list[str]) -> tuple[str, float]:
    # Root node is index 0
    feat_idx = int(clf.tree_.feature[0])
    thr = float(clf.tree_.threshold[0])
    if feat_idx < 0:
        # No split learned (can happen if data degenerate)
        return ("<no_split>", np.nan)
    return (feature_names[feat_idx], thr)


def _balanced_cv_score(
    X: pd.DataFrame,
    y: pd.Series,
    clf: DecisionTreeClassifier,
    folds: int,
    seed: int,
) -> tuple[float, float, np.ndarray]:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy")
    return float(scores.mean()), float(scores.std(ddof=1)), scores


def _bootstrap_stability(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    criterion: str,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(X)

    rows = []
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)  # resample with replacement
        Xb = X.iloc[idx]
        yb = y.iloc[idx]

        clf = _fit_stump(Xb, yb, criterion=criterion, random_state=seed + b + 1)
        feat, thr = _extract_root_split(clf, feature_names)
        rows.append({"bootstrap": b, "feature": feat, "threshold_c": thr})

    return pd.DataFrame(rows)


def _save_plots(boot: pd.DataFrame, out_fig_dir: Path) -> None:
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    # Feature selection counts
    feat_counts = boot["feature"].value_counts().sort_values(ascending=False)

    feat_counts = boot["feature"].value_counts().sort_values(ascending=False)

    # Convert variable names → month labels
    feat_counts.index = [
        MONTH_LABELS.get(f, f) for f in feat_counts.index
    ]

    plt.figure(figsize=(9, 4))
    feat_counts.plot(kind="bar")
    plt.title("Decision-stump: selected split month frequency (bootstrap)")
    plt.xlabel("Month")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_fig_dir / "selected_feature_counts.png", dpi=300)
    plt.close()

    # Threshold histogram (drop NaNs)
    thr = boot["threshold_c"].dropna().to_numpy()
    if len(thr) > 0:
        plt.figure(figsize=(7, 4))
        plt.hist(thr, bins=25)
        plt.title("Decision-stump: split threshold distribution (°C, bootstrap)")
        plt.xlabel("Threshold (°C)")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(out_fig_dir / "bootstrap_threshold_hist.png", dpi=300)
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in_csv",
        type=Path,
        default=Path("outputs/sites/100dom_site_climate_model_table.csv"),
        help="Site-level climate table with photo_pathway and monthly t2m_clim_mXX_c columns",
    )
    ap.add_argument(
        "--criterion",
        type=str,
        default="entropy",
        choices=["gini", "entropy", "log_loss"],
        help="Tree split criterion (information gain if entropy)",
    )
    ap.add_argument("--folds", type=int, default=5, help="Stratified CV folds")
    ap.add_argument("--n_boot", type=int, default=300, help="Bootstrap replicates for stability")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument(
        "--include_hottest",
        action="store_true",
        help="Also include t2m_hottest_month_c as a candidate predictor",
    )
    ap.add_argument(
        "--out_table_dir",
        type=Path,
        default=Path("outputs/tables/decision_tree"),
        help="Directory for CSV/text outputs",
    )
    ap.add_argument(
        "--out_fig_dir",
        type=Path,
        default=Path("outputs/figures/decision_tree"),
        help="Directory for figure outputs",
    )
    args = ap.parse_args()

    if not args.in_csv.exists():
        raise FileNotFoundError(f"Missing input file: {args.in_csv}")

    args.out_table_dir.mkdir(parents=True, exist_ok=True)
    args.out_fig_dir.mkdir(parents=True, exist_ok=True)

    df, X, y = _load_data(args.in_csv, include_hottest=args.include_hottest)
    feature_names = list(X.columns)

    # Fit stump once on full data to get the "best" split from the full sample
    clf_full = _fit_stump(X, y, criterion=args.criterion, random_state=args.seed)
    best_feat, best_thr = _extract_root_split(clf_full, feature_names)

    # CV evaluation (balanced accuracy)
    # IMPORTANT: use a fresh estimator for CV (sklearn clones internally but we keep it simple)
    clf_for_cv = DecisionTreeClassifier(max_depth=1, criterion=args.criterion, random_state=args.seed)
    cv_mean, cv_sd, cv_scores = _balanced_cv_score(X, y, clf_for_cv, folds=args.folds, seed=args.seed)

    # Bootstrap stability
    boot = _bootstrap_stability(
        X=X,
        y=y,
        feature_names=feature_names,
        criterion=args.criterion,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    boot_path = args.out_table_dir / "bootstrap_thresholds.csv"
    boot.to_csv(boot_path, index=False)

    # Summaries
    feat_counts = boot["feature"].value_counts()
    top_feat = feat_counts.index[0] if len(feat_counts) else "<none>"
    top_feat_pct = float(feat_counts.iloc[0] / len(boot) * 100.0) if len(feat_counts) else 0.0

    thr_vals = boot.loc[boot["feature"] == top_feat, "threshold_c"].dropna().to_numpy()
    thr_med = float(np.median(thr_vals)) if len(thr_vals) else np.nan
    thr_q025 = float(np.quantile(thr_vals, 0.025)) if len(thr_vals) else np.nan
    thr_q975 = float(np.quantile(thr_vals, 0.975)) if len(thr_vals) else np.nan

    # Write a short report
    report_path = args.out_table_dir / "stump_summary.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Decision-stump (depth=1) threshold selection\n")
        f.write("==========================================\n\n")
        f.write(f"Input CSV: {args.in_csv}\n")
        f.write(f"Rows used (C3/C4 only, complete cases): {len(X)}\n")
        f.write(f"Class counts:\n{y.value_counts().to_string()}\n\n")

        f.write("Full-data best split\n")
        f.write("-------------------\n")
        f.write(f"Criterion: {args.criterion}\n")
        f.write(f"Selected variable: {best_feat}\n")
        f.write(f"Split threshold (°C): {best_thr:.4f}\n\n")

        f.write("Cross-validated performance\n")
        f.write("---------------------------\n")
        f.write(f"Metric: balanced_accuracy\n")
        f.write(f"Folds: {args.folds}\n")
        f.write(f"Mean ± SD: {cv_mean:.4f} ± {cv_sd:.4f}\n")
        f.write(f"Per-fold scores: {np.array2string(cv_scores, precision=4)}\n\n")

        f.write("Bootstrap stability\n")
        f.write("-------------------\n")
        f.write(f"Bootstraps: {args.n_boot}\n")
        f.write(f"Most frequent variable: {top_feat} ({top_feat_pct:.1f}% of bootstraps)\n")
        f.write("Threshold distribution for most frequent variable:\n")
        f.write(f"Median (°C): {thr_med:.4f}\n")
        f.write(f"95% interval (2.5–97.5%): [{thr_q025:.4f}, {thr_q975:.4f}]\n\n")

        f.write(f"Wrote bootstrap table: {boot_path}\n")

    _save_plots(boot, args.out_fig_dir)

    print(f"[OK] Wrote: {boot_path}")
    print(f"[OK] Wrote: {report_path}")
    print(f"[OK] Wrote figures to: {args.out_fig_dir}")
    print()
    print("[Summary]")
    print(f"Full-data split: {best_feat} @ {best_thr:.3f} °C")
    print(f"CV balanced accuracy: {cv_mean:.3f} ± {cv_sd:.3f}")
    print(f"Most frequent bootstrap variable: {top_feat} ({top_feat_pct:.1f}%)")
    if not np.isnan(thr_med):
        print(f"Bootstrap threshold median for {top_feat}: {thr_med:.3f} °C "
              f"(95% [{thr_q025:.3f}, {thr_q975:.3f}])")


if __name__ == "__main__":
    main()