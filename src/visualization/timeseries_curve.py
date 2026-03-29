# src/visualization/timeseries_curve.py
"""
Figure 2: Mean monthly temperature climatology curves by Photosynthetic Pathway Class.

- Uses 30-year monthly climatology columns t2m_clim_m01_c ... t2m_clim_m12_c
- Computes group-wise mean across sites for each month (C3, C4, Mixed)
- Plots clean mean curves (no scatter, no spline)
- Optionally shades ±1 SD envelope (off by default)

Input:
  outputs/sites/site_climate_model_table.csv
Required columns:
  sitename, photo_pathway, t2m_clim_m01_c ... t2m_clim_m12_c

Output:
  outputs/figures/monthly_mean_timeseries_by_pathway.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = Path("outputs/sites/100dom_site_climate_model_table.csv")
OUT_PNG = Path("outputs/figures/monthly_mean_timeseries_by_pathway.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

MONTH_COLS = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
MONTHS = np.arange(1, 13)
MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

GROUPS = ["C3", "C4", "Mixed"]

# Color choice: muted dominant class + vivid minority classes
COLORS = {
    "C3": "#1b9e77",    # teal/green
    "C4": "#d95f02",    # orange
    "Mixed": "#7570b3", # purple
}

def load_wide(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_csv(path)

    required = {"sitename", "photo_pathway", *MONTH_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    # Ensure numeric months
    for c in MONTH_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Drop rows missing any monthly value
    df = df.dropna(subset=MONTH_COLS)

    # Keep only desired groups
    df = df[df["photo_pathway"].isin(GROUPS)].copy()

    return df

def compute_group_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """
    Returns:
      means: index=group, columns=month 1..12
      sds:   index=group, columns=month 1..12
      n_sites: unique sitename per group
    """
    n_sites = {g: df.loc[df["photo_pathway"] == g, "sitename"].nunique() for g in GROUPS}

    means = {}
    sds = {}
    for g in GROUPS:
        sub = df[df["photo_pathway"] == g]
        m = sub[MONTH_COLS].mean(axis=0).to_numpy()
        sd = sub[MONTH_COLS].std(axis=0, ddof=1).to_numpy()
        means[g] = m
        sds[g] = sd

    means_df = pd.DataFrame(means, index=MONTHS).T  # rows=group, cols=month
    sds_df = pd.DataFrame(sds, index=MONTHS).T
    return means_df, sds_df, n_sites

def plot_mean_curves(
    means: pd.DataFrame,
    sds: pd.DataFrame,
    n_sites: dict[str, int],
    out_png: Path,
    shade_sd: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.5))

    for g in GROUPS:
        y = means.loc[g].to_numpy()
        ax.plot(
            MONTHS,
            y,
            linewidth=2.4 if g != "C3" else 2.0,
            color=COLORS[g],
            label=f"{g} (n={n_sites[g]} sites)",
        )

        if shade_sd:
            sd = sds.loc[g].to_numpy()
            ax.fill_between(
                MONTHS,
                y - sd,
                y + sd,
                color=COLORS[g],
                alpha=0.12,
                linewidth=0,
            )

    ax.set_title("Monthly Mean Temperature Climatology Averaged by Photosynthetic Pathway Class (1996–2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean monthly temperature (°C)")

    ax.set_xticks(MONTHS)
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_xlim(1, 12)

    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.grid(axis="x", visible=False)

    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

def main() -> None:
    df = load_wide(IN_CSV)
    means, sds, n_sites = compute_group_stats(df)
    plot_mean_curves(means, sds, n_sites, OUT_PNG, shade_sd=False)
    print(f"[OK] Wrote: {OUT_PNG}")

if __name__ == "__main__":
    main()