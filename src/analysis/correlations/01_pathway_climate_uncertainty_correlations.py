from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

# Optional p-values if SciPy is available
try:
    from scipy.stats import pearsonr, spearmanr  # type: ignore
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


DEFAULT_IN = Path("outputs/sites/100dom_site_climate_model_table.csv")
DEFAULT_OUTDIR = Path("outputs/tables/correlations")


# --- Threshold sweep definition (your spec) ---
T_MIN = 12.0
T_MAX = 27.0
T_STEP = 0.5


def _pick_group_col(df: pd.DataFrame, user_group_col: str | None) -> str | None:
    if user_group_col and user_group_col in df.columns:
        return user_group_col

    # Common candidates in geospatial pipelines
    candidates = [
        "dryland_region",
        "region",
        "study_region",
        "continent",
        "koeppen_geiger",
        "primary_veg_type",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _point_biserial(
    x: pd.Series, y_binary: pd.Series
) -> tuple[float, float | None]:
    """
    Point-biserial == Pearson correlation between a continuous variable and a 0/1 variable.
    Returns (r, p) where p may be None if SciPy isn't available.
    """
    x = pd.to_numeric(x, errors="coerce")
    y = pd.to_numeric(y_binary, errors="coerce")

    m = x.notna() & y.notna()
    x = x[m].astype(float)
    y = y[m].astype(float)

    if len(x) < 3:
        return np.nan, None

    r = float(np.corrcoef(x.to_numpy(), y.to_numpy())[0, 1])
    if HAS_SCIPY:
        _, p = pearsonr(x.to_numpy(), y.to_numpy())
        return r, float(p)
    return r, None


def _spearman(
    a: pd.Series, b: pd.Series
) -> tuple[float, float | None]:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    m = a.notna() & b.notna()
    a = a[m].astype(float)
    b = b[m].astype(float)

    if len(a) < 3:
        return np.nan, None

    if HAS_SCIPY:
        r, p = spearmanr(a.to_numpy(), b.to_numpy())
        return float(r), float(p)
    # pandas spearman (no p-value)
    return float(pd.Series(a).corr(pd.Series(b), method="spearman")), None


def compute_instability_metrics(
    df: pd.DataFrame,
    temp_col: str = "t2m_hottest_month_c",
) -> pd.DataFrame:
    """
    For each site, compute:
      - flip_count: number of label transitions across increasing thresholds
      - first_T_c4: smallest T where predicted label becomes C4
      - last_T_c3: largest T where predicted label remains C3
      - ambiguity_band_width: first_T_c4 - last_T_c3 (0 if no flip in [T_MIN, T_MAX])
    Using rule: predict C4 when temp >= T else C3.
    """
    Ts = np.round(np.arange(T_MIN, T_MAX + 1e-9, T_STEP), 2)

    out_rows = []
    for _, r in df.iterrows():
        temp = r.get(temp_col, np.nan)
        if pd.isna(temp):
            out_rows.append(
                {
                    "sitename": r["sitename"],
                    "flip_count": np.nan,
                    "first_T_c4": np.nan,
                    "last_T_c3": np.nan,
                    "ambiguity_band_width": np.nan,
                }
            )
            continue

        preds = np.where(float(temp) >= Ts, "C4", "C3")

        # flip count (transitions between consecutive thresholds)
        flip_count = int(np.sum(preds[1:] != preds[:-1]))

        # first threshold where prediction becomes C4 (if ever)
        idx_c4 = np.where(preds == "C4")[0]
        first_T_c4 = float(Ts[idx_c4[0]]) if len(idx_c4) else np.nan

        # last threshold where prediction is C3 (if ever)
        idx_c3 = np.where(preds == "C3")[0]
        last_T_c3 = float(Ts[idx_c3[-1]]) if len(idx_c3) else np.nan

        # ambiguity band width (meaningful only if both exist)
        if np.isfinite(first_T_c4) and np.isfinite(last_T_c3) and first_T_c4 > last_T_c3:
            band = float(first_T_c4 - last_T_c3)
        else:
            band = 0.0 if flip_count == 0 else np.nan

        out_rows.append(
            {
                "sitename": r["sitename"],
                "flip_count": flip_count,
                "first_T_c4": first_T_c4,
                "last_T_c3": last_T_c3,
                "ambiguity_band_width": band,
            }
        )

    return pd.DataFrame(out_rows)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Correlation diagnostics for pathway separability + threshold instability."
    )
    ap.add_argument("--in_csv", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument(
        "--group_col",
        type=str,
        default=None,
        help="Optional column to stratify correlations (e.g., dryland_region). "
             "If omitted, tries common candidates, else runs global only.",
    )
    args = ap.parse_args()

    if not args.in_csv.exists():
        raise FileNotFoundError(f"Missing input file: {args.in_csv}")

    df = pd.read_csv(args.in_csv)

    required = {"sitename", "photo_pathway", "t2m_hottest_month_c", "t2m_annual_range_c"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    group_col = _pick_group_col(df, args.group_col)

    # --- 1 & 2: Point-biserial correlations (C3 vs C4 only) ---
    df_bin = df[df["photo_pathway"].isin(["C3", "C4"])].copy()
    df_bin["is_c4"] = (df_bin["photo_pathway"] == "C4").astype(int)

    def iter_groups(d: pd.DataFrame):
        yield ("__GLOBAL__", "__GLOBAL__", d)
        if group_col is not None:
            for gv, sub in d.groupby(group_col):
                yield (group_col, str(gv), sub)

    rows_pb = []
    for gcol, gval, sub in iter_groups(df_bin):
        n = int(sub["sitename"].nunique())

        r1, p1 = _point_biserial(sub["t2m_hottest_month_c"], sub["is_c4"])
        rows_pb.append(
            {
                "group_col": gcol,
                "group_value": gval,
                "n_sites": n,
                "x_var": "t2m_hottest_month_c",
                "y_var": "is_c4 (C4=1, C3=0)",
                "method": "point_biserial (pearson on 0/1)",
                "r": r1,
                "p_value": p1,
            }
        )

        r2, p2 = _point_biserial(sub["t2m_annual_range_c"], sub["is_c4"])
        rows_pb.append(
            {
                "group_col": gcol,
                "group_value": gval,
                "n_sites": n,
                "x_var": "t2m_annual_range_c",
                "y_var": "is_c4 (C4=1, C3=0)",
                "method": "point_biserial (pearson on 0/1)",
                "r": r2,
                "p_value": p2,
            }
        )

    out_pb = pd.DataFrame(rows_pb)

    # --- 3 & 4: Spearman correlations using instability metrics (all pathways) ---
    inst = compute_instability_metrics(df, temp_col="t2m_hottest_month_c")
    df_inst = df.merge(inst, on="sitename", how="left")

    rows_sp = []
    for gcol, gval, sub in iter_groups(df_inst):
        n = int(sub["sitename"].nunique())

        r3, p3 = _spearman(sub["flip_count"], sub["t2m_annual_range_c"])
        rows_sp.append(
            {
                "group_col": gcol,
                "group_value": gval,
                "n_sites": n,
                "x_var": "flip_count",
                "y_var": "t2m_annual_range_c",
                "method": "spearman",
                "rho": r3,
                "p_value": p3,
            }
        )

        r4, p4 = _spearman(sub["ambiguity_band_width"], sub["t2m_annual_range_c"])
        rows_sp.append(
            {
                "group_col": gcol,
                "group_value": gval,
                "n_sites": n,
                "x_var": "ambiguity_band_width",
                "y_var": "t2m_annual_range_c",
                "method": "spearman",
                "rho": r4,
                "p_value": p4,
            }
        )

    out_sp = pd.DataFrame(rows_sp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_pb_path = args.out_dir / "01_pointbiserial_pathway_vs_temperature_by_group.csv"
    out_sp_path = args.out_dir / "02_spearman_instability_vs_annual_range_by_group.csv"

    out_pb.to_csv(out_pb_path, index=False)
    out_sp.to_csv(out_sp_path, index=False)

    print(f"[OK] Wrote: {out_pb_path}")
    print(f"[OK] Wrote: {out_sp_path}")
    print(f"[info] group_col used: {group_col if group_col is not None else '(none; global only)'}")
    if not HAS_SCIPY:
        print("[info] SciPy not found; p-values omitted. Install scipy to add p-values.")


if __name__ == "__main__":
    main()