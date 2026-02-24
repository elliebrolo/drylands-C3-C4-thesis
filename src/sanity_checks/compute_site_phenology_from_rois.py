from __future__ import annotations

import re
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Optional: peak finding
try:
    from scipy.signal import find_peaks
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


META_CSV = Path("data/processed/metadata.csv")
SITES_DIR = Path("data/raw/phenocamSites")
OUT_DIR = Path("outputs/phenology")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Tunable parameters
# -----------------------------
NDVI_COL = "ndvi_mean"
WEIGHT_COL = "image_count"
DATE_COL = "date"
YEAR_COL = "year"
DOY_COL = "doy"

# peak detection parameters (reasonable defaults for 3-day series)
MIN_PEAK_DISTANCE_DAYS = 45          # minimum separation between peaks
MIN_PEAK_PROMINENCE = 0.03           # NDVI prominence threshold (tune if needed)
SMOOTH_ROLLING_DAYS = 15             # rolling median window in "days" (approx)
MAX_PEAKS_TO_KEEP = 2                # 1 vs 2 peaks decision uses top 2 peaks


ROI_ID_RE = re.compile(r"_(\d+)_ndvi_3day\.csv$", re.IGNORECASE)


@dataclass
class PeakResult:
    n_peaks: int
    peak_doys: List[int]
    peak_values: List[float]


def _rolling_median(y: np.ndarray, window_points: int) -> np.ndarray:
    if window_points <= 1:
        return y
    s = pd.Series(y)
    return s.rolling(window_points, center=True, min_periods=max(1, window_points // 2)).median().to_numpy()


def _fallback_find_peaks(y: np.ndarray, min_dist_pts: int, prominence: float) -> np.ndarray:
    """
    Simple local-max peak detection fallback if SciPy isn't available.
    """
    idxs = []
    for i in range(1, len(y) - 1):
        if np.isnan(y[i - 1]) or np.isnan(y[i]) or np.isnan(y[i + 1]):
            continue
        if y[i] > y[i - 1] and y[i] >= y[i + 1]:
            idxs.append(i)

    if not idxs:
        return np.array([], dtype=int)

    idxs = np.array(idxs, dtype=int)

    # crude prominence filter: peak must exceed local baseline by "prominence"
    kept = []
    for i in idxs:
        left = max(0, i - min_dist_pts)
        right = min(len(y), i + min_dist_pts + 1)
        baseline = np.nanmedian(np.r_[y[left:i], y[i+1:right]])
        if np.isnan(baseline):
            continue
        if (y[i] - baseline) >= prominence:
            kept.append(i)

    if not kept:
        return np.array([], dtype=int)

    # enforce min distance by greedily taking highest peaks first
    kept = np.array(kept, dtype=int)
    order = np.argsort(y[kept])[::-1]
    selected = []
    for i in kept[order]:
        if all(abs(i - j) >= min_dist_pts for j in selected):
            selected.append(i)

    return np.array(sorted(selected), dtype=int)


def detect_peaks_for_year(df_year: pd.DataFrame) -> PeakResult:
    """
    Detect up to two dominant peaks in NDVI time series for a single year.
    Returns peak DOYs and values (sorted by peak value desc).
    """
    # Ensure sorted and numeric
    d = df_year.sort_values(DOY_COL).copy()
    y = pd.to_numeric(d[NDVI_COL], errors="coerce").to_numpy()

    # smooth (rolling median)
    # Approx conversion from "days" to points: 3-day aggregation => ~1 point per 3 days
    window_points = max(1, int(round(SMOOTH_ROLLING_DAYS / 3)))
    y_smooth = _rolling_median(y, window_points)

    min_dist_pts = max(1, int(round(MIN_PEAK_DISTANCE_DAYS / 3)))

    if HAS_SCIPY:
        peaks, props = find_peaks(
            y_smooth,
            distance=min_dist_pts,
            prominence=MIN_PEAK_PROMINENCE
        )
    else:
        peaks = _fallback_find_peaks(y_smooth, min_dist_pts=min_dist_pts, prominence=MIN_PEAK_PROMINENCE)

    if len(peaks) == 0:
        # fallback: use max as a single "peak" if any data exists
        if np.all(np.isnan(y_smooth)):
            return PeakResult(n_peaks=0, peak_doys=[], peak_values=[])
        i = int(np.nanargmax(y_smooth))
        return PeakResult(n_peaks=1, peak_doys=[int(d.iloc[i][DOY_COL])], peak_values=[float(y_smooth[i])])

    # keep top K by peak value
    peak_vals = y_smooth[peaks]
    top_idx = np.argsort(peak_vals)[::-1][:MAX_PEAKS_TO_KEEP]
    chosen = peaks[top_idx]
    chosen_vals = y_smooth[chosen]
    chosen_doys = d.iloc[chosen][DOY_COL].astype(int).tolist()

    # sort by peak value descending
    order = np.argsort(chosen_vals)[::-1]
    chosen_doys = [chosen_doys[i] for i in order]
    chosen_vals = [float(chosen_vals[i]) for i in order]

    return PeakResult(n_peaks=len(chosen_doys), peak_doys=chosen_doys, peak_values=chosen_vals)


def parse_roi_id(path: Path) -> Optional[str]:
    m = ROI_ID_RE.search(path.name)
    if not m:
        return None
    return m.group(1)


def load_ndvi_csv(path: Path) -> pd.DataFrame:
    # phenocam csvs have many comment lines starting with '#'
    df = pd.read_csv(path, comment="#")
    # enforce core cols
    for col in [DATE_COL, YEAR_COL, DOY_COL, NDVI_COL, WEIGHT_COL]:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {path}")
    # numeric coercions
    df[NDVI_COL] = pd.to_numeric(df[NDVI_COL], errors="coerce")
    df[WEIGHT_COL] = pd.to_numeric(df[WEIGHT_COL], errors="coerce").fillna(0)
    df[DOY_COL] = pd.to_numeric(df[DOY_COL], errors="coerce")
    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, YEAR_COL, DOY_COL])
    df[YEAR_COL] = df[YEAR_COL].astype(int)
    df[DOY_COL] = df[DOY_COL].astype(int)
    return df


def combine_rois(rois: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine multiple ROI timeseries into a single site-level series per date,
    using image_count-weighted NDVI mean.
    """
    parts = []
    for roi_id, df in rois.items():
        d = df[[DATE_COL, YEAR_COL, DOY_COL, NDVI_COL, WEIGHT_COL]].copy()
        d["roi_id"] = roi_id
        parts.append(d)

    all_df = pd.concat(parts, ignore_index=True)

    # Weighted average per date
    # NDVI_weighted = sum(ndvi * w) / sum(w)
    # keep only what we need
    d = all_df[[DATE_COL, YEAR_COL, DOY_COL, NDVI_COL, WEIGHT_COL, "roi_id"]].copy()

    # valid rows for weighted mean
    d["_valid"] = d[NDVI_COL].notna() & (d[WEIGHT_COL] > 0)
    d["_xw"] = np.where(d["_valid"], d[NDVI_COL] * d[WEIGHT_COL], np.nan)
    d["_w"] = np.where(d["_valid"], d[WEIGHT_COL], np.nan)

    g = d.groupby([DATE_COL, YEAR_COL, DOY_COL], as_index=False)

    out = g.agg(
        xw_sum=("_xw", "sum"),
        w_sum=("_w", "sum"),
        n_rois_present=("roi_id", "size"),
        n_rois_valid=("_valid", "sum"),
    )

    out[NDVI_COL] = out["xw_sum"] / out["w_sum"]
    out = out.drop(columns=["xw_sum"])
    return out


def find_roi_files_for_site(sitename: str) -> List[Path]:
    # recursive search: filename starts with sitename and ends with _ndvi_3day.csv
    pattern = f"{sitename}*_ndvi_3day.csv"
    return list(SITES_DIR.rglob(pattern))


def compute_site_year_metrics(
    sitename: str,
    photo_pathway: str,
    lat: float,
    roi_files: List[Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      - roi_yearly_metrics: one row per ROI-year
      - site_yearly_metrics: one row per site-year (combined ROIs)
    """
    rois: Dict[str, pd.DataFrame] = {}
    for p in roi_files:
        roi_id = parse_roi_id(p) or "unknown"
        rois[roi_id] = load_ndvi_csv(p)

    # ROI-level metrics
    roi_rows = []
    for roi_id, df in rois.items():
        for yr, dfy in df.groupby(YEAR_COL):
            # coverage metrics
            nd = dfy[NDVI_COL]
            coverage = float(nd.notna().mean()) if len(nd) else np.nan
            img_med = float(pd.to_numeric(dfy[WEIGHT_COL], errors="coerce").median()) if len(dfy) else np.nan

            peaks = detect_peaks_for_year(dfy)

            roi_rows.append({
                "sitename": sitename,
                "photo_pathway": photo_pathway,
                "lat": lat,
                "roi_id": roi_id,
                "year": int(yr),
                "n_obs": int(len(dfy)),
                "coverage_frac": coverage,
                "image_count_median": img_med,
                "n_peaks": peaks.n_peaks,
                "peak1_doy": peaks.peak_doys[0] if peaks.n_peaks >= 1 else np.nan,
                "peak1_ndvi": peaks.peak_values[0] if peaks.n_peaks >= 1 else np.nan,
                "peak2_doy": peaks.peak_doys[1] if peaks.n_peaks >= 2 else np.nan,
                "peak2_ndvi": peaks.peak_values[1] if peaks.n_peaks >= 2 else np.nan,
            })

    roi_yearly = pd.DataFrame(roi_rows)

    # combined series
    site_ts = combine_rois(rois)

    # site-level yearly metrics (combined)
    site_rows = []
    for yr, dfy in site_ts.groupby(YEAR_COL):
        peaks = detect_peaks_for_year(dfy.rename(columns={NDVI_COL: NDVI_COL}))
        nd = dfy[NDVI_COL]
        coverage = float(nd.notna().mean()) if len(nd) else np.nan

        site_rows.append({
            "sitename": sitename,
            "photo_pathway": photo_pathway,
            "lat": lat,
            "year": int(yr),
            "n_obs": int(len(dfy)),
            "coverage_frac": coverage,
            "n_rois": int(len(rois)),
            "n_peaks": peaks.n_peaks,
            "peak1_doy": peaks.peak_doys[0] if peaks.n_peaks >= 1 else np.nan,
            "peak1_ndvi": peaks.peak_values[0] if peaks.n_peaks >= 1 else np.nan,
            "peak2_doy": peaks.peak_doys[1] if peaks.n_peaks >= 2 else np.nan,
            "peak2_ndvi": peaks.peak_values[1] if peaks.n_peaks >= 2 else np.nan,
        })

    site_yearly = pd.DataFrame(site_rows)

    # diagnostic: bimodality source (within ROI vs between ROI heterogeneity)
    # Rule:
    #  - if combined has 2 peaks:
    #      - if >=1 ROI also has 2 peaks in that year => within_roi
    #      - else if ROIs are each 1 peak but peak1_doy differs a lot => between_roi
    #      - else unknown
    #  - else none
    bimod_source = []
    for _, row in site_yearly.iterrows():
        yr = int(row["year"])
        if int(row["n_peaks"]) < 2:
            bimod_source.append("none")
            continue

        roi_y = roi_yearly[roi_yearly["year"] == yr].copy()
        if roi_y.empty:
            bimod_source.append("unknown")
            continue

        any_roi_two = (roi_y["n_peaks"] >= 2).any()
        if any_roi_two:
            bimod_source.append("within_roi")
            continue

        # all ROIs unimodal: check spread in peak timing
        peaks1 = roi_y["peak1_doy"].dropna().to_numpy()
        if len(peaks1) < 2:
            bimod_source.append("unknown")
            continue

        # if peaks separated by > ~45 days => between_roi heterogeneity
        spread = float(np.nanmax(peaks1) - np.nanmin(peaks1))
        bimod_source.append("between_roi" if spread >= 45 else "unknown")

    site_yearly["bimodality_source"] = bimod_source

    return roi_yearly, site_yearly


def main():
    meta = pd.read_csv(META_CSV)
    required = {"sitename", "photo_pathway", "lat"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"metadata.csv missing columns: {sorted(missing)}")

    meta = meta.dropna(subset=["sitename", "photo_pathway", "lat"]).copy()

    all_roi = []
    all_site = []
    not_found = []

    for i, r in meta.iterrows():
        sitename = str(r["sitename"])
        photo_pathway = str(r["photo_pathway"])
        lat = float(r["lat"])

        roi_files = find_roi_files_for_site(sitename)
        if not roi_files:
            # collect a few potential nearby candidates for debugging
            nearby = list(SITES_DIR.rglob(f"*{sitename.split('.')[0]}*ndvi*.csv"))[:5]
            not_found.append({
                "sitename": sitename,
                "hint_examples": "; ".join([p.name for p in nearby]) if nearby else ""
            })
            continue

        roi_yearly, site_yearly = compute_site_year_metrics(
            sitename=sitename,
            photo_pathway=photo_pathway,
            lat=lat,
            roi_files=roi_files,
        )
        all_roi.append(roi_yearly)
        all_site.append(site_yearly)

        if (i + 1) % 10 == 0:
            print(f"Processed {i+1}/{len(meta)} sites...")

    roi_out = pd.concat(all_roi, ignore_index=True) if all_roi else pd.DataFrame()
    site_out = pd.concat(all_site, ignore_index=True) if all_site else pd.DataFrame()

    roi_path = OUT_DIR / "roi_yearly_metrics.csv"
    site_path = OUT_DIR / "site_yearly_metrics.csv"
    miss_path = OUT_DIR / "sites_missing_ndvi.csv"

    roi_out.to_csv(roi_path, index=False)
    site_out.to_csv(site_path, index=False)
    pd.DataFrame(not_found).to_csv(miss_path, index=False)

    print(f"\nWrote:\n- {roi_path}\n- {site_path}\n- {miss_path}")
    if not_found:
        print(f"\nWARNING: {len(not_found)} sites had no matching *_ndvi_3day.csv files.")


if __name__ == "__main__":
    main()