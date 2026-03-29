# src/visualization/timeseries_curve_BSk.py
"""
Faceted monthly mean temperature climatology curves by climate type,
with C3 / C4 / Mixed shown within each panel.

Purpose:
- Lets you inspect whether pathway groups still differ within a given
  Koeppen-Geiger climate class.
- Especially useful for BSk, where all three pathway groups are present.

Input:
  outputs/sites/100dom_site_climate_model_table.csv

Required columns:
  sitename
  koeppen_geiger
  photo_pathway
  t2m_clim_m01_c ... t2m_clim_m12_c

Output:
  outputs/figures/monthly_mean_timeseries_faceted_by_climate_type.png
"""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = Path("outputs/sites/100dom_site_climate_model_table.csv")
OUT_PNG = Path("outputs/figures/monthly_mean_timeseries_faceted_by_climate_type.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

MONTH_COLS = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
MONTHS = np.arange(1, 13)
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CLIMATE_TYPES = ["BSk", "Csa", "Cfa", "Dfb"]
PATHWAY_GROUPS = ["C3", "C4", "Mixed"]

COLORS = {
    "C3": "#1b9e77",    # teal/green
    "C4": "#d95f02",    # orange
    "Mixed": "#7570b3", # purple
}

def load_wide(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_csv(path)

    required = {"sitename", "koeppen_geiger", "photo_pathway", *MONTH_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    df["koeppen_geiger"] = df["koeppen_geiger"].astype(str).str.strip()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    for c in MONTH_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=MONTH_COLS)
    df = df[df["koeppen_geiger"].isin(CLIMATE_TYPES)].copy()
    df = df[df["photo_pathway"].isin(PATHWAY_GROUPS)].copy()

    return df

def compute_panel_stats(
    df: pd.DataFrame,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, dict[str, int]]]:
    """
    Returns:
      means[climate][pathway] -> np.ndarray length 12
      sds[climate][pathway]   -> np.ndarray length 12
      n_sites[climate][pathway] -> unique site count
    """
    means: dict[str, dict[str, np.ndarray]] = {}
    sds: dict[str, dict[str, np.ndarray]] = {}
    n_sites: dict[str, dict[str, int]] = {}

    for climate in CLIMATE_TYPES:
        means[climate] = {}
        sds[climate] = {}
        n_sites[climate] = {}

        climate_df = df[df["koeppen_geiger"] == climate]

        for pathway in PATHWAY_GROUPS:
            sub = climate_df[climate_df["photo_pathway"] == pathway]
            n = sub["sitename"].nunique()
            n_sites[climate][pathway] = n

            if n == 0:
                means[climate][pathway] = np.full(12, np.nan)
                sds[climate][pathway] = np.full(12, np.nan)
            else:
                means[climate][pathway] = sub[MONTH_COLS].mean(axis=0).to_numpy()
                sds[climate][pathway] = sub[MONTH_COLS].std(axis=0, ddof=1).to_numpy()

    return means, sds, n_sites

def plot_facets(
    means: dict[str, dict[str, np.ndarray]],
    sds: dict[str, dict[str, np.ndarray]],
    n_sites: dict[str, dict[str, int]],
    out_png: Path,
    shade_sd: bool = False,
) -> None:
    n_panels = len(CLIMATE_TYPES)
    ncols = 2
    nrows = math.ceil(n_panels / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(13.5, 8.5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).flatten()

    # Compute global y-limits from all non-NaN means for consistent comparison
    all_y = []
    for climate in CLIMATE_TYPES:
        for pathway in PATHWAY_GROUPS:
            y = means[climate][pathway]
            all_y.extend(y[~np.isnan(y)])
    y_min = min(all_y) - 1.0 if all_y else 0
    y_max = max(all_y) + 1.0 if all_y else 30

    for i, climate in enumerate(CLIMATE_TYPES):
        ax = axes[i]

        climate_total = sum(n_sites[climate].values())
        subtitle_parts = [f"{p}={n_sites[climate][p]}" for p in PATHWAY_GROUPS]
        ax.set_title(f"{climate} (total n={climate_total}; " + ", ".join(subtitle_parts) + ")", fontsize=11)

        has_any_line = False

        for pathway in PATHWAY_GROUPS:
            y = means[climate][pathway]
            n = n_sites[climate][pathway]

            if n == 0:
                continue

            has_any_line = True
            ax.plot(
                MONTHS,
                y,
                color=COLORS[pathway],
                linewidth=2.2,
                label=f"{pathway} (n={n})",
            )

            if shade_sd and n >= 2:
                sd = sds[climate][pathway]
                ax.fill_between(
                    MONTHS,
                    y - sd,
                    y + sd,
                    color=COLORS[pathway],
                    alpha=0.12,
                    linewidth=0,
                )

        if not has_any_line:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

        ax.set_xticks(MONTHS)
        ax.set_xticklabels(MONTH_LABELS)
        ax.set_xlim(1, 12)
        ax.set_ylim(y_min, y_max)

        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.grid(axis="x", visible=False)

        # Keep a legend in every panel so each facet stands on its own
        ax.legend(frameon=False, loc="upper left", fontsize=9)

    # Hide any unused subplot slots
    for j in range(n_panels, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        "Monthly Mean Temperature Climatology by Pathway Group Within Climate Type (1996–2025)",
        fontsize=15,
        y=0.98,
    )
    fig.supxlabel("Month")
    fig.supylabel("Mean monthly temperature (°C)")

    fig.tight_layout(rect=[0.03, 0.04, 1, 0.95])
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def main() -> None:
    df = load_wide(IN_CSV)
    means, sds, n_sites = compute_panel_stats(df)
    plot_facets(means, sds, n_sites, OUT_PNG, shade_sd=False)
    print(f"[OK] Wrote: {OUT_PNG}")

if __name__ == "__main__":
    main()