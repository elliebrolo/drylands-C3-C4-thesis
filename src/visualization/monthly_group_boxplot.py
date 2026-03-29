"""
Outputs:
- outputs/figures/monthly_temp_boxplots_by_pathway.png: boxplots of monthly temperature climatology by photosynthetic pathway group (C3/C4/Mixed)
"""


from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


IN_CSV = Path("outputs/sites/100dom_site_climate_model_table.csv")
OUT_PNG = Path("outputs/figures/monthly_temp_boxplots_by_pathway.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

MONTH_COLS = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
MONTHS = np.arange(1, 13)
MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

PATHWAY_KEEP = ["C3", "C4", "Mixed"]

# Color palette (minority classes pop, C3 subdued)
COLORS = {
    "C3": "#1b9e77",    # teal/green
    "C4": "#d95f02",    # orange
    "Mixed": "#7570b3", # purple
}


def load_long_monthly(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_csv(path)

    required = {"sitename", "photo_pathway", *MONTH_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    long = df.melt(
        id_vars=["sitename", "photo_pathway"],
        value_vars=MONTH_COLS,
        var_name="month_col",
        value_name="temp_c",
    ).dropna(subset=["temp_c"])

    long["month"] = long["month_col"].str.extract(r"m(\d{2})").astype(int)

    long = long[long["photo_pathway"].isin(PATHWAY_KEEP)].copy()

    return long[["sitename", "photo_pathway", "month", "temp_c"]]


def grouped_monthly_boxplot(long: pd.DataFrame, out_png: Path) -> None:

    fig, ax = plt.subplots(figsize=(14, 6))

    width = 0.22
    offsets = {"C3": -0.25, "C4": 0.0, "Mixed": +0.25}

    n_by_group = {
        g: long.loc[long["photo_pathway"] == g, "sitename"].nunique()
        for g in PATHWAY_KEEP
    }

    for group in PATHWAY_KEEP:
        positions = MONTHS + offsets[group]

        data = [
            long.loc[
                (long["photo_pathway"] == group) &
                (long["month"] == m),
                "temp_c"
            ].values
            for m in MONTHS
        ]

        bp = ax.boxplot(
            data,
            positions=positions,
            widths=width,
            patch_artist=True,
            showfliers=False,
            medianprops={"linewidth": 2.2, "color": "black"},
            boxprops={"linewidth": 1.1},
            whiskerprops={"linewidth": 1.1},
            capprops={"linewidth": 1.1},
        )

        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[group])
            patch.set_alpha(0.8)
            patch.set_edgecolor("black")

    ax.set_title(
        "Boxplots of Monthly Temperature Climatology by Photosynthetic Pathway Class (1996-2025)",
        fontsize=13,
    )

    ax.set_ylabel("Mean Monthly Temperature (°C)")
    ax.set_xlabel("Month")

    ax.set_xticks(MONTHS)
    ax.set_xticklabels(MONTH_LABELS)

    ax.set_xlim(0.5, 12.5)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.grid(axis="x", visible=False)

    handles = [
        plt.Line2D([0], [0], color=COLORS[g], lw=6)
        for g in PATHWAY_KEEP
    ]
    labels = [f"{g} ({n_by_group[g]} sites)" for g in PATHWAY_KEEP]

    ax.legend(
        handles,
        labels,
        frameon=False,
        loc="upper right"
    )

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    long = load_long_monthly(IN_CSV)
    grouped_monthly_boxplot(long, OUT_PNG)
    print(f"[OK] Wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()