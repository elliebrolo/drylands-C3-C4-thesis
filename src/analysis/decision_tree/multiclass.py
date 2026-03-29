#!/usr/bin/env python3
"""
Multiclass decision-tree sensitivity analysis (C3 vs C4 vs Mixed).

Goal
----
Let the data pick:
- which monthly temperature variable best splits the classes
- the optimal split threshold (°C)
and evaluate:
- cross-validated performance (balanced accuracy; macro-average recall)
- stability via bootstrap resampling (feature + threshold)

Inputs
------
A site-level CSV that includes:
- photo_pathway in {C3, C4, Mixed}
- monthly climatology columns: t2m_clim_m01_c ... t2m_clim_m12_c
Optionally (flag): t2m_hottest_month_c

Outputs (default)
-----------------
- outputs/tables/decision_tree_multiclass/tree_summary.txt
- outputs/tables/decision_tree_multiclass/bootstrap_splits.csv
- outputs/figures/decision_tree_multiclass/selected_feature_counts.png
- outputs/figures/decision_tree_multiclass/bootstrap_threshold_hist.png
"""

from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix


MONTH_FEATURES = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
MONTH_LABELS = {
    f"t2m_clim_m{m:02d}_c": lab
    for m, lab in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        start=1,
    )
}


def _load_data(in_csv: Path, include_hottest: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    df = pd.read_csv(in_csv)

    if "photo_pathway" not in df.columns:
        raise ValueError("Input CSV missing required column: photo_pathway")

    keep_classes = ["C3", "C4", "Mixed"]
    df = df[df["photo_pathway"].isin(keep_classes)].copy()
    if df.empty:
        raise ValueError("No rows left after filtering to C3/C4/Mixed. Check photo_pathway values.")

    features = MONTH_FEATURES.copy()
    if include_hottest:
        if "t2m_hottest_month_c" not in df.columns:
            raise ValueError("include_hottest=True but CSV missing: t2m_hottest_month_c")
        features.append("t2m_hottest_month_c")

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing feature columns: {missing}")

    X = df[features].apply(pd.to_numeric, errors="coerce")
    y = df["photo_pathway"].astype(str).str.strip()

    keep = ~X.isna().any(axis=1) & y.notna()
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)
    df = df.loc[keep].reset_index(drop=True)

    if len(X) < 10:
        raise ValueError(f"Too few usable rows after cleaning: {len(X)}")

    present = sorted(y.unique().tolist())
    if len(present) < 3:
        raise ValueError(f"Expected 3 classes (C3,C4,Mixed) but found: {present}")

    return df, X, y


def _fit_tree(X: pd.DataFrame, y: pd.Series, criterion: str, depth: int, seed: int) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(max_depth=depth, criterion=criterion, random_state=seed)
    clf.fit(X, y)
    return clf


def _extract_root_split(clf: DecisionTreeClassifier, feature_names: list[str]) -> tuple[str, float]:
    feat_idx = int(clf.tree_.feature[0])
    thr = float(clf.tree_.threshold[0])
    if feat_idx < 0:
        return ("<no_split>", np.nan)
    return (feature_names[feat_idx], thr)


def _root_node_summary(clf: DecisionTreeClassifier, class_names: list[str]) -> dict:
    tree = clf.tree_
    left_id = int(tree.children_left[0])
    right_id = int(tree.children_right[0])

    if left_id < 0 or right_id < 0:
        return {
            "has_split": False,
            "left_pred": "<none>",
            "right_pred": "<none>",
            "left_counts": {},
            "right_counts": {},
        }

    left_counts = tree.value[left_id][0].astype(float)
    right_counts = tree.value[right_id][0].astype(float)

    left_pred = class_names[int(np.argmax(left_counts))]
    right_pred = class_names[int(np.argmax(right_counts))]

    return {
        "has_split": True,
        "left_pred": left_pred,
        "right_pred": right_pred,
        "left_counts": {c: int(round(v)) for c, v in zip(class_names, left_counts)},
        "right_counts": {c: int(round(v)) for c, v in zip(class_names, right_counts)},
    }


def _safe_folds(y: pd.Series, requested: int) -> int:
    min_class = int(y.value_counts().min())
    return max(2, min(requested, min_class))


def _balanced_cv_score(X: pd.DataFrame, y: pd.Series, criterion: str, depth: int, folds: int, seed: int) -> tuple[int, float, float, np.ndarray]:
    folds = _safe_folds(y, folds)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    clf = DecisionTreeClassifier(max_depth=depth, criterion=criterion, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy")
    sd = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
    return folds, float(scores.mean()), sd, scores


def _bootstrap_stability(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    criterion: str,
    depth: int,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(X)
    rows = []

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        Xb = X.iloc[idx]
        yb = y.iloc[idx]

        clf = _fit_tree(Xb, yb, criterion=criterion, depth=depth, seed=seed + b + 1)
        feat, thr = _extract_root_split(clf, feature_names)
        rows.append({"bootstrap": b, "feature": feat, "threshold_c": thr})

    return pd.DataFrame(rows)


def _save_plots(boot: pd.DataFrame, out_fig_dir: Path) -> None:
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    feat_counts = boot["feature"].value_counts().sort_values(ascending=False)
    feat_counts.index = [MONTH_LABELS.get(f, f) for f in feat_counts.index]

    plt.figure(figsize=(9, 4))
    feat_counts.plot(kind="bar")
    plt.title("Multiclass tree: selected split month frequency (bootstrap)")
    plt.xlabel("Month")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_fig_dir / "selected_feature_counts.png", dpi=300)
    plt.close()

    thr = boot["threshold_c"].dropna().to_numpy()
    if len(thr) > 0:
        plt.figure(figsize=(7, 4))
        plt.hist(thr, bins=25)
        plt.title("Multiclass tree: split threshold distribution (°C, bootstrap)")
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
        help="Tree split criterion",
    )
    ap.add_argument("--depth", type=int, default=1, help="Tree max depth (1 = stump; try 2-3 for sensitivity)")
    ap.add_argument("--folds", type=int, default=5, help="Stratified CV folds (auto-clamped to min class size)")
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
    class_names = ["C3", "C4", "Mixed"]

    # Fit on full data
    clf_full = _fit_tree(X, y, criterion=args.criterion, depth=args.depth, seed=args.seed)
    best_feat, best_thr = _extract_root_split(clf_full, feature_names)
    root_info = _root_node_summary(clf_full, class_names)

    # CV performance
    folds_used, cv_mean, cv_sd, cv_scores = _balanced_cv_score(
        X, y, criterion=args.criterion, depth=args.depth, folds=args.folds, seed=args.seed
    )

    # Confusion matrix on full-data fit (for intuition; not CV)
    y_pred_full = clf_full.predict(X)
    cm = confusion_matrix(y, y_pred_full, labels=class_names)

    # Bootstrap stability
    boot = _bootstrap_stability(
        X=X,
        y=y,
        feature_names=feature_names,
        criterion=args.criterion,
        depth=args.depth,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    boot_path = args.out_table_dir / "bootstrap_splits.csv"
    boot.to_csv(boot_path, index=False)

    # Summaries for report
    feat_counts = boot["feature"].value_counts()
    top_feat = feat_counts.index[0] if len(feat_counts) else "<none>"
    top_feat_pct = float(feat_counts.iloc[0] / len(boot) * 100.0) if len(feat_counts) else 0.0

    thr_vals = boot.loc[boot["feature"] == top_feat, "threshold_c"].dropna().to_numpy()
    thr_med = float(np.median(thr_vals)) if len(thr_vals) else np.nan
    thr_q025 = float(np.quantile(thr_vals, 0.025)) if len(thr_vals) else np.nan
    thr_q975 = float(np.quantile(thr_vals, 0.975)) if len(thr_vals) else np.nan

    # Write report
    report_path = args.out_table_dir / "tree_summary.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Multiclass decision-tree threshold sensitivity\n")
        f.write("============================================\n\n")
        f.write(f"Input CSV: {args.in_csv}\n")
        f.write(f"Rows used (C3/C4/Mixed, complete cases): {len(X)}\n")
        f.write("Class counts:\n")
        f.write(y.value_counts().to_string())
        f.write("\n\n")

        f.write("Full-data best root split\n")
        f.write("------------------------\n")
        f.write(f"Criterion: {args.criterion}\n")
        f.write(f"Max depth: {args.depth}\n")
        f.write(f"Selected variable: {best_feat} ({MONTH_LABELS.get(best_feat, best_feat)})\n")
        f.write(f"Root threshold (°C): {best_thr:.4f}\n\n")

        if root_info["has_split"]:
            f.write("Root split behavior (full-data fit)\n")
            f.write("----------------------------------\n")
            f.write(f"Left node prediction:  {root_info['left_pred']}  counts={root_info['left_counts']}\n")
            f.write(f"Right node prediction: {root_info['right_pred']} counts={root_info['right_counts']}\n\n")

        f.write("Cross-validated performance\n")
        f.write("---------------------------\n")
        f.write("Metric: balanced_accuracy (multiclass macro-recall)\n")
        f.write(f"Folds requested: {args.folds} (used: {folds_used})\n")
        f.write(f"Mean ± SD: {cv_mean:.4f} ± {cv_sd:.4f}\n")
        f.write(f"Per-fold scores: {np.array2string(cv_scores, precision=4)}\n\n")

        f.write("Full-data confusion matrix (diagnostic)\n")
        f.write("--------------------------------------\n")
        f.write("Rows=true, Cols=pred, labels=[C3,C4,Mixed]\n")
        f.write(np.array2string(cm))
        f.write("\n\n")

        f.write("Bootstrap stability\n")
        f.write("-------------------\n")
        f.write(f"Bootstraps: {args.n_boot}\n")
        f.write(f"Most frequent root variable: {top_feat} ({MONTH_LABELS.get(top_feat, top_feat)}) "
                f"({top_feat_pct:.1f}% of bootstraps)\n")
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
    print(f"Full-data root split: {MONTH_LABELS.get(best_feat, best_feat)} ({best_feat}) @ {best_thr:.3f} °C")
    print(f"CV balanced accuracy (macro-recall): {cv_mean:.3f} ± {cv_sd:.3f} (folds used: {folds_used})")
    print(f"Top bootstrap variable: {MONTH_LABELS.get(top_feat, top_feat)} ({top_feat_pct:.1f}%)")
    if not np.isnan(thr_med):
        print(f"Bootstrap threshold median for {MONTH_LABELS.get(top_feat, top_feat)}: {thr_med:.3f} °C "
              f"(95% [{thr_q025:.3f}, {thr_q975:.3f}])")


if __name__ == "__main__":
    main()