# analysis/phenology_plots.py
import os
import json
import glob
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ORG = "./organized_data"
OUT_DIR = "./output"
PLOTS_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# --- output policy (choose one) ---
CLEAN_OUTPUT = True      # set True to remove old PNGs before each run
VERSIONED_RUN = False    # set True to write plots into a timestamped subfolder

def _prepare_output_root() -> str:
    """
    Returns the plots root to use for this run.
    If CLEAN_OUTPUT: deletes existing PNGs under PLOTS_DIR (recursively).
    If VERSIONED_RUN: uses output/plots/<YYYYmmdd_HHMMSS>/... to preserve history.
    """
    root = PLOTS_DIR
    if VERSIONED_RUN:
        from datetime import datetime as _dt
        root = os.path.join(PLOTS_DIR, _dt.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(root, exist_ok=True)
        return root

    if CLEAN_OUTPUT and os.path.exists(PLOTS_DIR):
        for p in glob.glob(os.path.join(PLOTS_DIR, "**", "*.png"), recursive=True):
            try:
                os.remove(p)
            except Exception:
                pass
    os.makedirs(PLOTS_DIR, exist_ok=True)
    return PLOTS_DIR


# ---------- helpers ----------

def _load_site_type(site_dir: str) -> str:
    """Read Photosynthetic_Type from the site's metadata; default 'Unknown'."""
    meta_files = glob.glob(os.path.join(site_dir, "metadata", "*_meta.json"))
    for mf in meta_files:
        try:
            with open(mf) as f:
                data = json.load(f)
            return data.get("phenocam_site", {}).get("Photosynthetic_Type", "Unknown")
        except Exception:
            continue
    return "Unknown"


def _load_site_climate(site_dir: str) -> tuple[float | None, float | None]:
    """
    Try to read MAT (°C) and MAP (mm) from the site's metadata JSON.
    Accepts several key spellings, case-insensitively.
    Returns (MAT, MAP) or (None, None) if not found.
    """
    def pick_num(d: dict, name_candidates: list[str]) -> float | None:
        lowered = {k.lower(): v for k, v in d.items()}
        for nm in name_candidates:
            if nm in lowered and isinstance(lowered[nm], (int, float)):
                return float(lowered[nm])
        for k, v in d.items():
            if any(nm in k.lower() for nm in name_candidates) and isinstance(v, (int, float)):
                return float(v)
        return None

    meta_files = glob.glob(os.path.join(site_dir, "metadata", "*_meta.json"))
    for mf in meta_files:
        try:
            with open(mf) as f:
                data = json.load(f)
        except Exception:
            continue

        scopes = [data]
        if isinstance(data.get("phenocam_site"), dict):
            scopes.append(data["phenocam_site"])

        for scope in scopes:
            mat = pick_num(scope, ["mat", "mean_annual_temperature", "mean annual temperature"])
            map_ = pick_num(scope, [
                "map", "mean_annual_precipitation", "mean annual precipitation",
                "precip", "annual_precip", "annual precipitation"
            ])
            if (mat is not None) or (map_ is not None):
                return mat, map_
    return None, None


def _group_dirname(ptype: str) -> str:
    """Map Photosynthetic_Type to one of the four output folders."""
    s = (ptype or "").strip().lower()
    if "mixed" in s:
        return "mixed"
    if "c3" in s:
        return "c3-dominant"
    if "c4" in s:
        return "c4-dominant"
    return "unknown"

def _is_unknown_type(ptype: str) -> bool:
    """True if Photosynthetic_Type would be classified into the 'unknown' output folder."""
    return _group_dirname(ptype) == "unknown"


def _pick_roi_files(site_dir: str):
    """
    Return (timeseries_csv, transition_dates_csv) for the site.
    Prefer simplified products; fall back to 1day products.
    If multiple ROIs exist, the first match is used.
    """
    ts = glob.glob(os.path.join(site_dir, "roi_color_timeseries", "*_simplified_1day.csv"))
    if not ts:
        ts = glob.glob(os.path.join(site_dir, "roi_color_timeseries", "*_1day.csv"))

    trans = glob.glob(os.path.join(site_dir, "phenological_transitions", "*_simplified_transition_dates.csv"))
    if not trans:
        trans = glob.glob(os.path.join(site_dir, "phenological_transitions", "*_1day_transition_dates.csv"))

    return (ts[0] if ts else None), (trans[0] if trans else None)


def _load_timeseries(ts_file: str) -> pd.DataFrame:
    """
    Load a *_1day.csv or *_simplified_1day.csv.
    Keeps original column names; creates smooth_gcc_mean if only 'smooth_gcc' exists.
    """
    df = pd.read_csv(ts_file, comment="#")
    if "smooth_gcc_mean" not in df.columns and "smooth_gcc" in df.columns:
        df["smooth_gcc_mean"] = df["smooth_gcc"]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["doy"] = df["date"].dt.dayofyear
    return df


def _ci_picker(df: pd.DataFrame):
    """Case-insensitive column name picker."""
    cmap = {c.lower().strip(): c for c in df.columns}
    def pick(*cands: str) -> str:
        for c in cands:
            key = c.lower().strip()
            if key in cmap:
                return cmap[key]
        raise KeyError(f"Missing columns {cands}; available={list(df.columns)}")
    return pick


def _load_transitions(path: str, preferred_gcc=("gcc_90", "gcc_75", "gcc_mean")) -> pd.DataFrame | None:
    """
    Read a transition_dates CSV with header comments.
    Keep original column names; choose one gcc_value row (try preferred order).
    """
    if not path or not os.path.exists(path):
        return None

    td = pd.read_csv(path, comment="#")

    for col in td.columns:
        if col.lower().startswith("transition_"):
            td[col] = pd.to_datetime(td[col], errors="coerce")

    if "gcc_value" not in td.columns:
        return td

    chosen = None
    for g in preferred_gcc:
        sel = td[td["gcc_value"].astype(str).str.lower().eq(g.lower())]
        if not sel.empty:
            chosen = sel.copy()
            break
    return chosen if chosen is not None else td


def _compute_metrics(df_gcc: pd.DataFrame, td: pd.DataFrame) -> dict | None:
    """
    Compute simple phenology metrics from transitions (keeps original names).
    Returns dict or None if not enough info.
    """
    if td is None or td.empty:
        return None
    for need in ("direction", "year", "gcc_value", "transition_10", "transition_50", "transition_90"):
        if need not in td.columns:
            return None

    rising = td[td["direction"].astype(str).str.lower().eq("rising")]
    falling = td[td["direction"].astype(str).str.lower().eq("falling")]

    def usable(d: pd.DataFrame) -> bool:
        if d.empty:
            return False
        need = d[["transition_10", "transition_50", "transition_90"]]
        return not need.isna().all().any()

    if usable(rising):
        phase = rising.sort_values("year").tail(1)
    elif usable(falling):
        phase = falling.sort_values("year").tail(1)
    else:
        return None

    row = phase.iloc[0]
    try:
        greenup_dur = (row["transition_90"] - row["transition_10"]).days
        mid_doy = int(row["transition_50"].timetuple().tm_yday) if pd.notna(row["transition_50"]) else None
    except Exception:
        return None

    amp = None
    if "gcc_norm" in df_gcc.columns and not df_gcc["gcc_norm"].empty:
        amp = float(df_gcc["gcc_norm"].max() - df_gcc["gcc_norm"].min())

    metrics = {
        "phase": str(row["direction"]),
        "gcc_value": str(row["gcc_value"]),
        "year": int(row["year"]) if pd.notna(row["year"]) else None,
        "transition_10": row["transition_10"],
        "transition_50": row["transition_50"],
        "transition_90": row["transition_90"],
        "greenup_duration_days": greenup_dur,
        "transition_50_doy": mid_doy,
    }
    if amp is not None:
        metrics["gcc_norm_amplitude"] = amp
    return metrics


def _plot_site(site: str, df: pd.DataFrame, td: pd.DataFrame, ptype: str, plots_root: str = PLOTS_DIR):
    """Save a simple GCC plot with transition lines (if present) into a group subfolder."""
    plt.figure(figsize=(10, 4))

    if "gcc_mean" in df.columns:
        plt.plot(df["date"], df["gcc_mean"], ".", alpha=0.25, markersize=1)
    if "smooth_gcc_mean" in df.columns:
        plt.plot(df["date"], df["smooth_gcc_mean"], linewidth=1.5)

    if td is not None and not td.empty:
        for _, row in td.iterrows():
            for col in ("transition_10", "transition_25", "transition_50"):
                if col in td.columns and pd.notna(row[col]):
                    plt.axvline(pd.to_datetime(row[col]), linestyle="--", linewidth=0.8, color="k", alpha=0.5)

    plt.title(f"{site} — {ptype}")
    plt.xlabel("Date")
    plt.ylabel("GCC (smoothed)")
    plt.tight_layout()

    group_dir = os.path.join(plots_root, _group_dirname(ptype))
    os.makedirs(group_dir, exist_ok=True)
    plt.savefig(os.path.join(group_dir, f"{site}.png"), dpi=160)
    plt.close()


def _find_yearly_peaks(df: pd.DataFrame, doy_min=91, doy_max=304,
                       min_quantile=0.75, smooth_days=7) -> list[dict]:
    """
    Return a list of peak dicts: {year, peak_date, peak_doy, peak_value}
    Uses smooth_gcc_mean (rolling-mean smoothing), keeps peaks in [doy_min, doy_max],
    and filters below a per-year quantile threshold.
    """
    if "date" not in df.columns or "smooth_gcc_mean" not in df.columns:
        return []

    d = df.copy().dropna(subset=["date", "smooth_gcc_mean"]).sort_values("date")
    d["year"] = d["date"].dt.year
    d["doy"]  = d["date"].dt.dayofyear

    peaks = []
    for yr, g in d.groupby("year"):
        sub = g[(g["doy"] >= doy_min) & (g["doy"] <= doy_max)].copy()
        if sub.empty:
            continue

        sub["sg"] = sub["smooth_gcc_mean"].rolling(window=smooth_days, min_periods=1, center=True).mean()
        s = sub["sg"].values
        if len(s) < 3:
            continue

        diff = np.diff(s)
        sign = np.sign(diff)
        candidates = np.where((sign[:-1] > 0) & (sign[1:] <= 0))[0] + 1
        if len(candidates) == 0:
            continue

        thresh = np.quantile(sub["sg"].values, min_quantile)
        for idx in candidates:
            val = s[idx]
            if np.isnan(val) or val < thresh:
                continue
            peak_date = sub.iloc[idx]["date"]
            peaks.append({
                "year": int(yr),
                "peak_date": peak_date,
                "peak_doy": int(peak_date.timetuple().tm_yday),
                "peak_value": float(val),
            })
    return peaks


# ---------- main run ----------

def run():
    rows = []
    peaks_rows = []
    group_curves: dict[str, list[pd.DataFrame]] = {}

    plots_root = _prepare_output_root()

    for site in sorted(os.listdir(ORG)):
        site_dir = os.path.join(ORG, site)
        if not os.path.isdir(site_dir):
            continue

        ts_file, tr_file = _pick_roi_files(site_dir)
        if not ts_file:
            continue

        try:
            df = _load_timeseries(ts_file)
            if df.empty or "date" not in df.columns or "smooth_gcc_mean" not in df.columns:
                continue
        except Exception:
            continue

        gmin, gmax = df["smooth_gcc_mean"].min(), df["smooth_gcc_mean"].max()
        if gmax > gmin:
            df["gcc_norm"] = (df["smooth_gcc_mean"] - gmin) / (gmax - gmin)

        td = _load_transitions(tr_file)

        ptype = _load_site_type(site_dir)
        mat, map_ = _load_site_climate(site_dir)

        # -------- per-site row (always) --------
        base = {
            "site": site,
            "Photosynthetic_Type": ptype,
            "MAT": mat,
            "MAP": map_,
            "metrics_source": None,
            "transitions_available": bool(td is not None and not td.empty),
        }
        if "gcc_norm" in df.columns and not df["gcc_norm"].empty:
            base["gcc_norm_amplitude"] = float(df["gcc_norm"].max() - df["gcc_norm"].min())

        m = _compute_metrics(df, td)
        if m is not None:
            base.update(m)
            base["metrics_source"] = "transitions"
        else:
            base["metrics_source"] = "none"

        rows.append(base)

        # --- NEW: skip plotting for unknown sites ---
        if not _is_unknown_type(ptype):
            _plot_site(site, df, td, ptype, plots_root=plots_root)

        # for group averages: exclude unknown sites too
        if not _is_unknown_type(ptype):
            dfg = df.copy()
            dfg = dfg[(dfg["doy"] >= 91) & (dfg["doy"] <= 304)]
            if "gcc_norm" not in dfg.columns:
                gmin, gmax = dfg["smooth_gcc_mean"].min(), dfg["smooth_gcc_mean"].max()
                if gmax > gmin:
                    dfg["gcc_norm"] = (dfg["smooth_gcc_mean"] - gmin) / (gmax - gmin)
            if "gcc_norm" in dfg.columns and not dfg["gcc_norm"].empty:
                group_curves.setdefault(ptype, []).append(
                    dfg[["doy", "gcc_norm"]].rename(columns={"gcc_norm": "norm"})
                )

        # collect peaks (leave as-is; you can exclude unknown here too if desired)
        site_peaks = _find_yearly_peaks(df)
        for pk in site_peaks:
            pk.update({
                "site": site,
                "Photosynthetic_Type": ptype,
                "MAT": mat,
                "MAP": map_,
            })
            peaks_rows.append(pk)

    # write metrics (per-site) and peaks (per-year/peak)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(OUT_DIR, "site_metrics.csv"), index=False)

    peaks_df = pd.DataFrame(peaks_rows)
    if not peaks_df.empty:
        peaks_df.sort_values(["site", "year", "peak_doy"]).to_csv(
            os.path.join(OUT_DIR, "site_peaks.csv"), index=False
        )

    # -------- summaries (auto-run) --------
    def _flatten_cols(df):
        df = df.copy()
        df.columns = ["_".join([c for c in col if c]).strip("_") if isinstance(col, tuple) else col
                      for col in df.columns]
        return df

    print("Summarizing group metrics...")
    metrics_path = os.path.join(OUT_DIR, "site_metrics.csv")
    if os.path.exists(metrics_path):
        mdf = pd.read_csv(metrics_path)
        if not mdf.empty:
            numeric_candidates = [
                "greenup_duration_days", "transition_50_doy",
                "gcc_norm_amplitude", "MAT", "MAP"
            ]
            numeric_cols = [c for c in numeric_candidates if c in mdf.columns]

            counts = (
                mdf.groupby("Photosynthetic_Type")
                   .agg(n_sites=("site", "nunique"),
                        n_rows=("site", "size"),
                        n_with_transitions=("transitions_available", lambda s: int(s.fillna(False).sum())))
            )

            if numeric_cols:
                agg = {c: ["mean", "std", "median"] for c in numeric_cols}
                stats = mdf.groupby("Photosynthetic_Type")[numeric_cols].agg(agg)
                stats = _flatten_cols(stats).round(2)
                summary = counts.join(stats, how="outer").reset_index()
            else:
                summary = counts.reset_index()

            summary.to_csv(os.path.join(OUT_DIR, "group_metric_summary.csv"), index=False)

            if numeric_cols:
                mdf.groupby("Photosynthetic_Type")[numeric_cols].mean().round(2)\
                   .to_csv(os.path.join(OUT_DIR, "group_metric_means.csv"))
                mdf.groupby("Photosynthetic_Type")[numeric_cols].std().round(2)\
                   .to_csv(os.path.join(OUT_DIR, "group_metric_stds.csv"))

    print("Summarizing peaks...")
    peaks_path = os.path.join(OUT_DIR, "site_peaks.csv")
    if os.path.exists(peaks_path):
        pk = pd.read_csv(peaks_path, parse_dates=["peak_date"], infer_datetime_format=True)
        if not pk.empty:
            latest = (
                pk.sort_values(["site", "year", "peak_doy"])
                  .groupby(["site", "year"], as_index=False)
                  .tail(1)
            )
            peak_counts = pk.groupby(["site", "year"]).size()\
                            .rename("peaks_per_site_year").reset_index()
            latest = latest.merge(peak_counts, on=["site", "year"], how="left")

            num_cols = [c for c in ["peak_doy", "peaks_per_site_year", "MAT", "MAP"] if c in latest.columns]
            if num_cols:
                agg = {c: ["mean", "std", "median"] for c in num_cols}
                peak_summary = latest.groupby("Photosynthetic_Type")[num_cols].agg(agg)
                peak_summary = _flatten_cols(peak_summary).round(2).reset_index()
                peak_summary.to_csv(os.path.join(OUT_DIR, "group_peak_summary.csv"), index=False)

    # group average plot
    plt.figure(figsize=(10, 6))
    for grp, dfs in group_curves.items():
        if not dfs:
            continue
        merged = pd.concat(dfs).groupby("doy")["norm"]
        mean, std = merged.mean(), merged.std()
        #plt.plot(mean.index, mean.values, label=grp)
        #plt.fill_between(mean.index, mean - std, mean + std, alpha=0.3)
        plt.plot(mean.index, mean.values, linewidth=2.5, label=grp)
    plt.title("Average Normalized GCC by Photosynthetic Type (Apr–Oct)")
    plt.xlabel("DOY")
    plt.ylabel("Normalized GCC")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "group_average_gcc.png"), dpi=160)
    plt.close()


if __name__ == "__main__":
    run()
