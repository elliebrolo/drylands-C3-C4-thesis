from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


IN_CSV_DEFAULT = Path("outputs/sites/100dom_site_climate_model_table.csv")
OUT_DIR_DEFAULT = Path("outputs/tables/threshold_sweep")

DEFAULT_KEEP = ["C3", "C4"]


def standardize_str(x: object) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def predict_label(x: float, threshold_c: float) -> str:
    return "C4" if x >= threshold_c else "C3"


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true = y_true.astype(str)
    y_pred = y_pred.astype(str)

    c4_mask = y_true == "C4"
    c3_mask = y_true == "C3"

    n_c4 = int(c4_mask.sum())
    n_c3 = int(c3_mask.sum())
    n_total = int(len(y_true))

    tpr_c4 = np.nan
    tnr_c3 = np.nan
    bal_acc = np.nan
    acc = np.nan

    if n_c4 > 0:
        tpr_c4 = float((y_pred[c4_mask] == "C4").mean())
    if n_c3 > 0:
        tnr_c3 = float((y_pred[c3_mask] == "C3").mean())
    if n_c4 > 0 and n_c3 > 0:
        bal_acc = float((tpr_c4 + tnr_c3) / 2.0)
    if n_total > 0:
        acc = float((y_pred == y_true).mean())

    return {
        "n_sites": n_total,
        "n_c3": n_c3,
        "n_c4": n_c4,
        "tpr_c4": tpr_c4,
        "tnr_c3": tnr_c3,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
    }


def evaluate_thresholds(df: pd.DataFrame, thresholds: np.ndarray, x_col: str, y_col: str) -> pd.DataFrame:
    rows = []

    x = df[x_col].astype(float).to_numpy()
    y_true = df[y_col].astype(str).reset_index(drop=True)

    for T in thresholds:
        y_pred = pd.Series(np.where(x >= T, "C4", "C3"))
        m = compute_metrics(y_true, y_pred)

        rows.append({
            "threshold_c": float(T),
            **m,
        })

    return pd.DataFrame(rows)


def choose_best_threshold(perf_df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    tmp = perf_df.copy()

    if tmp.empty:
        return np.nan, tmp

    best_ba = tmp["balanced_accuracy"].max()
    tied = tmp.loc[tmp["balanced_accuracy"] == best_ba].copy()

    if len(tied) == 1:
        return float(tied.iloc[0]["threshold_c"]), tied

    # Tie-break 1: highest ordinary accuracy
    best_acc = tied["accuracy"].max()
    tied = tied.loc[tied["accuracy"] == best_acc].copy()

    if len(tied) == 1:
        return float(tied.iloc[0]["threshold_c"]), tied

    # Tie-break 2: choose the most central threshold among remaining ties
    center = tied["threshold_c"].median()
    tied["dist_to_center"] = (tied["threshold_c"] - center).abs()
    tied = tied.sort_values(["dist_to_center", "threshold_c"], ascending=[True, True])

    return float(tied.iloc[0]["threshold_c"]), tied


def evaluate_at_threshold(df: pd.DataFrame, threshold_c: float, x_col: str, y_col: str) -> dict:
    x = df[x_col].astype(float).to_numpy()
    y_true = df[y_col].astype(str).reset_index(drop=True)
    y_pred = pd.Series(np.where(x >= threshold_c, "C4", "C3"))
    return compute_metrics(y_true, y_pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=Path, default=IN_CSV_DEFAULT)
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR_DEFAULT)
    ap.add_argument("--group_col", type=str, default="koeppen_geiger")
    ap.add_argument("--x_col", type=str, default="t2m_hottest_month_c")
    ap.add_argument("--y_col", type=str, default="photo_pathway")
    ap.add_argument("--keep_pathways", type=str, default="C3,C4")
    ap.add_argument("--tmin", type=float, default=12.0)
    ap.add_argument("--tmax", type=float, default=27.0)
    ap.add_argument("--tstep", type=float, default=0.5)
    ap.add_argument("--min_group_n", type=int, default=5)
    args = ap.parse_args()

    if not args.in_csv.exists():
        raise FileNotFoundError(f"Missing input file: {args.in_csv}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.in_csv)

    required = {"sitename", args.group_col, args.x_col, args.y_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    keep_pathways = [s.strip() for s in args.keep_pathways.split(",") if s.strip()]

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    df[args.group_col] = df[args.group_col].apply(standardize_str)
    df[args.y_col] = df[args.y_col].apply(standardize_str)
    df[args.x_col] = pd.to_numeric(df[args.x_col], errors="coerce")

    df = df[df[args.y_col].isin(keep_pathways)].copy()
    df = df.dropna(subset=[args.x_col])

    if set(keep_pathways) != {"C3", "C4"}:
        raise ValueError(
            f"This script is for binary threshold analysis. "
            f"Use keep_pathways=C3,C4. Got: {keep_pathways}"
        )

    thresholds = np.round(np.arange(args.tmin, args.tmax + 1e-9, args.tstep), 6)

    # ----------------------------
    # Global threshold sweep
    # ----------------------------
    global_perf = evaluate_thresholds(df, thresholds, x_col=args.x_col, y_col=args.y_col)
    global_perf.insert(0, "group_col", "__GLOBAL__")
    global_perf.insert(1, "group_value", "__GLOBAL__")

    global_best_threshold, global_ties = choose_best_threshold(global_perf)

    global_best_row = global_perf.loc[global_perf["threshold_c"] == global_best_threshold].iloc[[0]].copy()
    global_best_row["tie_count"] = int(len(global_ties))
    global_best_row["tied_threshold_min_c"] = float(global_ties["threshold_c"].min())
    global_best_row["tied_threshold_max_c"] = float(global_ties["threshold_c"].max())

    out_global_sweep = args.out_dir / "01_global_threshold_sweep.csv"
    out_global_best = args.out_dir / "01_best_global_threshold.csv"
    global_perf.to_csv(out_global_sweep, index=False)
    global_best_row.to_csv(out_global_best, index=False)

    # ----------------------------
    # Group-specific threshold sweep
    # ----------------------------
    sweep_rows = []
    best_rows = []
    transfer_rows = []

    grouped = df.groupby(args.group_col, dropna=False)

    for group_value, gdf in grouped:
        n_sites_group = int(gdf["sitename"].nunique())

        if n_sites_group < args.min_group_n:
            continue

        y_counts = gdf[args.y_col].value_counts(dropna=False)
        n_c3 = int(y_counts.get("C3", 0))
        n_c4 = int(y_counts.get("C4", 0))

        # Need both classes to evaluate balanced accuracy
        if n_c3 == 0 or n_c4 == 0:
            continue

        perf = evaluate_thresholds(gdf, thresholds, x_col=args.x_col, y_col=args.y_col)
        perf.insert(0, "group_col", args.group_col)
        perf.insert(1, "group_value", group_value)
        sweep_rows.append(perf)

        best_threshold, tied = choose_best_threshold(perf)
        best_row = perf.loc[perf["threshold_c"] == best_threshold].iloc[[0]].copy()
        best_row["tie_count"] = int(len(tied))
        best_row["tied_threshold_min_c"] = float(tied["threshold_c"].min())
        best_row["tied_threshold_max_c"] = float(tied["threshold_c"].max())
        best_rows.append(best_row)

        local_metrics = evaluate_at_threshold(gdf, best_threshold, x_col=args.x_col, y_col=args.y_col)
        global_metrics_on_group = evaluate_at_threshold(gdf, global_best_threshold, x_col=args.x_col, y_col=args.y_col)

        transfer_rows.append({
            "group_col": args.group_col,
            "group_value": group_value,
            "n_sites": local_metrics["n_sites"],
            "n_c3": local_metrics["n_c3"],
            "n_c4": local_metrics["n_c4"],
            "global_threshold_c": global_best_threshold,
            "group_optimal_threshold_c": best_threshold,
            "abs_delta_from_global_c": abs(best_threshold - global_best_threshold),
            "signed_delta_from_global_c": best_threshold - global_best_threshold,

            "balanced_accuracy_group_opt": local_metrics["balanced_accuracy"],
            "accuracy_group_opt": local_metrics["accuracy"],
            "tpr_c4_group_opt": local_metrics["tpr_c4"],
            "tnr_c3_group_opt": local_metrics["tnr_c3"],

            "balanced_accuracy_global_opt": global_metrics_on_group["balanced_accuracy"],
            "accuracy_global_opt": global_metrics_on_group["accuracy"],
            "tpr_c4_global_opt": global_metrics_on_group["tpr_c4"],
            "tnr_c3_global_opt": global_metrics_on_group["tnr_c3"],

            "delta_balanced_accuracy_local_minus_global":
                local_metrics["balanced_accuracy"] - global_metrics_on_group["balanced_accuracy"],
            "delta_accuracy_local_minus_global":
                local_metrics["accuracy"] - global_metrics_on_group["accuracy"],
        })

    if sweep_rows:
        group_sweep = pd.concat(sweep_rows, ignore_index=True)
    else:
        group_sweep = pd.DataFrame()

    if best_rows:
        group_best = pd.concat(best_rows, ignore_index=True)
    else:
        group_best = pd.DataFrame()

    transfer_df = pd.DataFrame(transfer_rows)

    out_group_sweep = args.out_dir / "01_threshold_sweep_by_climate_group.csv"
    out_group_best = args.out_dir / "01_best_threshold_by_climate_group.csv"
    out_transfer = args.out_dir / "01_threshold_transferability_by_climate_group.csv"

    group_sweep.to_csv(out_group_sweep, index=False)
    group_best.to_csv(out_group_best, index=False)
    transfer_df.to_csv(out_transfer, index=False)

    print(f"[OK] Wrote: {out_global_sweep}")
    print(f"[OK] Wrote: {out_global_best}")
    print(f"[OK] Wrote: {out_group_sweep}")
    print(f"[OK] Wrote: {out_group_best}")
    print(f"[OK] Wrote: {out_transfer}")

    print(f"[INFO] Global selected threshold: {global_best_threshold:.3f}")
    if not transfer_df.empty:
        print("[INFO] Climate groups evaluated:")
        print(transfer_df[["group_value", "group_optimal_threshold_c", "abs_delta_from_global_c",
                           "balanced_accuracy_group_opt", "balanced_accuracy_global_opt",
                           "delta_balanced_accuracy_local_minus_global"]].to_string(index=False))


if __name__ == "__main__":
    main()