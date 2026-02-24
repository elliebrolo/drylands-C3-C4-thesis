from __future__ import annotations

from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_IN = Path("outputs/phenology/site_level_corroboration.csv")
DEFAULT_OUTDIR = Path("outputs/phenology/plots/site_timeseries")

# Optional helpers (you said these exist)
DEFAULT_SITE_METRICS = Path("outputs/phenology/site_yearly_metrics.csv")
DEFAULT_ROI_METRICS = Path("outputs/phenology/roi_yearly_metrics.csv")


def _safe_filename(name: str) -> str:
    # keep it filesystem-safe across OSes
    name = name.strip()
    name = re.sub(r"[^\w\-.]+", "_", name)
    return name[:200] if len(name) > 200 else name


def _guess_cols(df: pd.DataFrame) -> tuple[str, str | None, str | None, str | None, str | None, str | None]:
    """
    Infer columns:
      (sitename, datetime_col, year_col, doy_col, value_col, label_col)

    Supports both:
      - a datetime-like column (date, mid_date, phenodate, timestamp, ...)
      - OR year + doy columns (year + doy/dayofyear)
    """
    # sitename
    if "sitename" not in df.columns:
        raise ValueError("Could not find sitename column (expected 'sitename').")
    site_col = "sitename"

    # label (optional)
    label_candidates = [c for c in ["photo_pathway", "label", "class"] if c in df.columns]
    label_col = label_candidates[0] if label_candidates else None

    # value (expand guess list)
    value_candidates = [
        c
        for c in [
            "ndvi_site",
            "ndvi",
            "evi",
            "gcc",
            "smooth",
            "value",
            "ndvi_mean",
            "ndvi_median",
            "ndvi_combined",
            "gcc_mean",
            "gcc_median",
        ]
        if c in df.columns
    ]
    value_col = value_candidates[0] if value_candidates else None

    # datetime-like
    preferred_date_names = [
        "date",
        "timestamp",
        "datetime",
        "day",
        "time",
        "mid_date",
        "phenodate",
        "t",
        "ymd",
    ]
    datetime_col = next((c for c in preferred_date_names if c in df.columns), None)

    # year + doy fallback
    year_candidates = [c for c in ["year", "Year", "YYYY"] if c in df.columns]
    year_col = year_candidates[0] if year_candidates else None

    doy_candidates = [c for c in ["doy", "dayofyear", "day_of_year", "DOY"] if c in df.columns]
    doy_col = doy_candidates[0] if doy_candidates else None

    # If datetime_col not found, try “best parseable” datetime column
    if datetime_col is None:
        best_col = None
        best_ok = -1
        for c in df.columns:
            if c in {site_col, value_col, label_col, year_col, doy_col}:
                continue
            s = pd.to_datetime(df[c], errors="coerce")
            ok = int(s.notna().sum())
            if ok > best_ok:
                best_ok = ok
                best_col = c
        if best_col is not None and best_ok > 0:
            datetime_col = best_col

    return site_col, datetime_col, year_col, doy_col, value_col, label_col


def _rolling_median(y: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return y
    return y.rolling(window=window, center=True, min_periods=max(2, window // 3)).median()


def _build_time_axis(
    df: pd.DataFrame,
    datetime_col: str | None,
    year_col: str | None,
    doy_col: str | None,
) -> tuple[pd.Series, str]:
    """
    Returns x series + xlabel.
    Priority:
      1) datetime_col -> parse to datetime
      2) year+doy -> convert to datetime (Jan-01 + doy-1)
      3) doy only -> numeric DOY
      4) year only -> numeric year (not ideal, but better than failing)
    """
    if datetime_col is not None and datetime_col in df.columns:
        x = pd.to_datetime(df[datetime_col], errors="coerce")
        return x, "Date"

    if year_col is not None and doy_col is not None and year_col in df.columns and doy_col in df.columns:
        y = pd.to_numeric(df[year_col], errors="coerce")
        d = pd.to_numeric(df[doy_col], errors="coerce")

        # Build date = Jan 1 + (doy-1)
        base = pd.to_datetime(y.astype("Int64").astype(str) + "-01-01", errors="coerce")
        x = base + pd.to_timedelta(d - 1, unit="D")
        return x, "Date"

    if doy_col is not None and doy_col in df.columns:
        x = pd.to_numeric(df[doy_col], errors="coerce")
        return x, "Day of Year"

    if year_col is not None and year_col in df.columns:
        x = pd.to_numeric(df[year_col], errors="coerce")
        return x, "Year"

    raise ValueError(
        "Could not build a time axis. Need either a datetime column, or (year + doy), or at least doy."
    )


def _load_metrics(metrics_csv: Path, kind: str) -> pd.DataFrame | None:
    """
    Load yearly peaks tables to annotate plots.

    Expected columns:
      site_yearly_metrics.csv: sitename,year,peak1_doy,peak1_ndvi,peak2_doy,peak2_ndvi
      roi_yearly_metrics.csv : sitename,roi_id,year,peak1_doy,peak1_ndvi,peak2_doy,peak2_ndvi
    """
    if metrics_csv is None:
        return None
    if not metrics_csv.exists():
        return None
    m = pd.read_csv(metrics_csv)
    need = {"sitename", "year", "peak1_doy", "peak1_ndvi"}
    if not need.issubset(set(m.columns)):
        # silently ignore if it’s not actually a peaks table
        return None
    m["year"] = pd.to_numeric(m["year"], errors="coerce")
    m["peak1_doy"] = pd.to_numeric(m["peak1_doy"], errors="coerce")
    m["peak1_ndvi"] = pd.to_numeric(m["peak1_ndvi"], errors="coerce")
    if "peak2_doy" in m.columns:
        m["peak2_doy"] = pd.to_numeric(m["peak2_doy"], errors="coerce")
    if "peak2_ndvi" in m.columns:
        m["peak2_ndvi"] = pd.to_numeric(m["peak2_ndvi"], errors="coerce")
    m["_metrics_kind"] = kind
    return m


def _annotate_peaks(
    ax: plt.Axes,
    df_site: pd.DataFrame,
    x: pd.Series,
    value_col: str,
    site: str,
    year_col: str | None,
    doy_col: str | None,
    site_metrics: pd.DataFrame | None,
    roi_metrics: pd.DataFrame | None,
    roi_col: str | None,
) -> None:
    """
    Annotate peak points (scatter) if:
      - We can convert (year + peak_doy) into dates on the x-axis, OR
      - x is numeric DOY and peaks are DOY.
    """
    if site_metrics is None and roi_metrics is None:
        return

    def _peaks_to_x(yy: pd.Series, dd: pd.Series) -> pd.Series:
        # if x is datetime, convert year+doy -> datetime
        if np.issubdtype(x.dtype, np.datetime64):
            base = pd.to_datetime(yy.astype("Int64").astype(str) + "-01-01", errors="coerce")
            return base + pd.to_timedelta(dd - 1, unit="D")
        # if x is numeric DOY, use DOY directly
        return dd

    # Site-level peaks
    if site_metrics is not None:
        m = site_metrics[site_metrics["sitename"] == site].copy()
        if not m.empty:
            px1 = _peaks_to_x(m["year"], m["peak1_doy"])
            py1 = m["peak1_ndvi"]
            ax.scatter(px1, py1, s=18, marker="o", label="peak1 (site-metrics)")

            if "peak2_doy" in m.columns and "peak2_ndvi" in m.columns:
                ok2 = m["peak2_doy"].notna() & m["peak2_ndvi"].notna()
                if ok2.any():
                    px2 = _peaks_to_x(m.loc[ok2, "year"], m.loc[ok2, "peak2_doy"])
                    py2 = m.loc[ok2, "peak2_ndvi"]
                    ax.scatter(px2, py2, s=18, marker="x", label="peak2 (site-metrics)")

    # ROI-level peaks (only annotate if plotting a single ROI OR if we have roi_id column)
    if roi_metrics is not None and roi_col is not None and roi_col in df_site.columns:
        rois = sorted(pd.unique(df_site[roi_col].dropna()))
        # Only annotate if a single ROI is present (otherwise too cluttered)
        if len(rois) == 1:
            rid = rois[0]
            m = roi_metrics[(roi_metrics["sitename"] == site) & (roi_metrics.get("roi_id") == rid)].copy()
            if not m.empty:
                px1 = _peaks_to_x(m["year"], m["peak1_doy"])
                py1 = m["peak1_ndvi"]
                ax.scatter(px1, py1, s=18, marker="o", label=f"peak1 (roi {rid})")

                if "peak2_doy" in m.columns and "peak2_ndvi" in m.columns:
                    ok2 = m["peak2_doy"].notna() & m["peak2_ndvi"].notna()
                    if ok2.any():
                        px2 = _peaks_to_x(m.loc[ok2, "year"], m.loc[ok2, "peak2_doy"])
                        py2 = m.loc[ok2, "peak2_ndvi"]
                        ax.scatter(px2, py2, s=18, marker="x", label=f"peak2 (roi {rid})")


def plot_one_site(
    df_site: pd.DataFrame,
    site: str,
    datetime_col: str | None,
    year_col: str | None,
    doy_col: str | None,
    value_col: str,
    label: str | None,
    out_png: Path,
    smooth_window: int,
    roi_col: str | None,
    site_metrics: pd.DataFrame | None,
    roi_metrics: pd.DataFrame | None,
) -> None:
    # build x-axis
    x, xlabel = _build_time_axis(df_site, datetime_col, year_col, doy_col)

    # drop rows where x or y is missing
    y = pd.to_numeric(df_site[value_col], errors="coerce")
    keep = x.notna() & y.notna()
    x = x[keep]
    y = y[keep]

    # sort by x
    order = np.argsort(x.values)
    x = x.iloc[order]
    y = y.iloc[order]

    # smooth
    y_smooth = _rolling_median(y, smooth_window)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(x, y, linewidth=1, alpha=0.65, label="raw")
    ax.plot(
        x,
        y_smooth,
        linewidth=2,
        label=f"rolling median (w={smooth_window})" if smooth_window > 1 else "raw",
    )

    _annotate_peaks(
        ax=ax,
        df_site=df_site.loc[keep].iloc[order],
        x=x,
        value_col=value_col,
        site=site,
        year_col=year_col,
        doy_col=doy_col,
        site_metrics=site_metrics,
        roi_metrics=roi_metrics,
        roi_col=roi_col,
    )

    title = site if label is None else f"{site} ({label})"
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(value_col)
    ax.grid(True, alpha=0.3)

    # make date labels nicer if datetime
    if np.issubdtype(x.dtype, np.datetime64):
        fig.autofmt_xdate()

    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=Path, default=DEFAULT_IN)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    ap.add_argument("--max_sites", type=int, default=0, help="0 = all sites")
    ap.add_argument("--site", type=str, default="", help="Plot only one site (exact sitename)")
    ap.add_argument("--smooth_window", type=int, default=15, help="Rolling-median window (points)")
    ap.add_argument("--date_col", type=str, default="", help="Override: datetime column name (preferred)")
    ap.add_argument("--year_col", type=str, default="", help="Override: year column name (for year+doy)")
    ap.add_argument("--doy_col", type=str, default="", help="Override: doy column name (for year+doy or doy)")
    ap.add_argument("--value_col", type=str, default="", help="Override: value column name (ndvi/evi/etc)")
    ap.add_argument("--label_col", type=str, default="", help="Override: label column name")
    ap.add_argument("--roi_col", type=str, default="", help="Optional: ROI id column name (e.g., roi_id)")
    ap.add_argument("--site_metrics_csv", type=Path, default=DEFAULT_SITE_METRICS, help="Optional site peaks table")
    ap.add_argument("--roi_metrics_csv", type=Path, default=DEFAULT_ROI_METRICS, help="Optional ROI peaks table")
    ap.add_argument("--no_metrics", action="store_true", help="Disable peak annotations from metrics CSVs")
    args = ap.parse_args()

    if not args.in_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.in_csv}")

    df = pd.read_csv(args.in_csv)

    site_col, datetime_col, year_col, doy_col, value_col, label_col = _guess_cols(df)

    # overrides
    if args.date_col:
        datetime_col = args.date_col
    if args.year_col:
        year_col = args.year_col
    if args.doy_col:
        doy_col = args.doy_col
    if args.value_col:
        value_col = args.value_col
    if args.label_col:
        label_col = args.label_col

    roi_col = args.roi_col if args.roi_col else ("roi_id" if "roi_id" in df.columns else None)

    if value_col is None or value_col not in df.columns:
        raise ValueError(
            "Could not infer the phenology value column. "
            "Pass --value_col explicitly.\n"
            f"Columns were: {list(df.columns)}"
        )

    if site_col not in df.columns:
        raise ValueError(f"Missing required site column: {site_col}")

    # Load metrics tables (optional)
    site_metrics = None
    roi_metrics = None
    if not args.no_metrics:
        site_metrics = _load_metrics(args.site_metrics_csv, kind="site")
        roi_metrics = _load_metrics(args.roi_metrics_csv, kind="roi")

    # If using datetime col, pre-parse once to avoid per-site work
    if datetime_col and datetime_col in df.columns:
        df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")

    # basic cleaning (value numeric; keep site present)
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[site_col, value_col])

    # optional single site
    if args.site:
        df = df[df[site_col] == args.site]
        if df.empty:
            raise ValueError(f"No rows found for site='{args.site}'")

    # choose sites
    sites = sorted(df[site_col].dropna().unique())
    if args.max_sites and args.max_sites > 0:
        sites = sites[: args.max_sites]

    if not sites:
        raise ValueError("No sites found after filtering/cleaning.")

    for i, site in enumerate(sites, start=1):
        df_site = df[df[site_col] == site].copy()

        # label (mode)
        label = None
        if label_col is not None and label_col in df_site.columns and not df_site[label_col].isna().all():
            label = df_site[label_col].mode(dropna=True).iloc[0] if not df_site[label_col].mode(dropna=True).empty else None

        out_png = args.outdir / f"{_safe_filename(site)}.png"

        # Plot (this will raise if no valid time axis can be built)
        plot_one_site(
            df_site=df_site,
            site=site,
            datetime_col=datetime_col,
            year_col=year_col,
            doy_col=doy_col,
            value_col=value_col,
            label=label,
            out_png=out_png,
            smooth_window=args.smooth_window,
            roi_col=roi_col,
            site_metrics=site_metrics,
            roi_metrics=roi_metrics,
        )

        if i % 10 == 0 or i == len(sites):
            print(f"Plotted {i}/{len(sites)} sites...")

    print(f"Done. Wrote PNGs to: {args.outdir}")


if __name__ == "__main__":
    main()