# src/analysis/hottest_month_by_pathway_boxplot.py

from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


IN_CSV = Path("outputs/sites/100dom_site_climate_model_table.csv")
OUT_PNG = Path("outputs/figures/hottest_month_distribution.png")
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

GROUPS = ["C3", "C4", "Mixed"]

COLORS = {
    "C3": "#1b9e77",    # teal/green
    "C4": "#d95f02",    # orange
    "Mixed": "#7570b3", # purple
}


def main():

    df = pd.read_csv(IN_CSV)

    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()
    df["t2m_hottest_month_c"] = pd.to_numeric(
        df["t2m_hottest_month_c"], errors="coerce"
    )

    df = df.dropna(subset=["t2m_hottest_month_c"])
    df = df[df["photo_pathway"].isin(GROUPS)]

    fig, ax = plt.subplots(figsize=(7, 5))

    data = []
    for g in GROUPS:
        vals = df.loc[df["photo_pathway"] == g, "t2m_hottest_month_c"].values
        data.append(vals)

    bp = ax.boxplot(
        data,
        patch_artist=True,
        showfliers=False,
        medianprops={"linewidth": 2, "color": "black"},
    )

    for patch, group in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(COLORS[group])
        patch.set_alpha(0.6)
        patch.set_edgecolor("black")

    # --- Add faded scatter points (jittered) ---
    rng = np.random.default_rng(42)

    for i, vals in enumerate(data, start=1):
        x_jitter = rng.normal(loc=i, scale=0.04, size=len(vals))
        ax.scatter(
            x_jitter,
            vals,
            s=18,
            color="black",
            alpha=0.25,
            edgecolors="none",
            zorder=2,
        )

    # --- Add mean markers + value labels ---
    means = [vals.mean() for vals in data]

    y_min, y_max = ax.get_ylim()
    y_offset = 0.01 * (y_max - y_min)   # tiny vertical nudge (optional)
    x_offset = 0.18                      # move label to the right of the box

    for i, mean_val in enumerate(means, start=1):

        # mean marker (keep at the category center)
        ax.scatter(
            i, mean_val,
            marker="o",
            s=30,
            color="black",
            zorder=4
        )

        # label to the right of the box, aligned with the mean marker
        ax.text(
            i + x_offset,
            mean_val + y_offset,
            f"{mean_val:.1f}°C",
            ha="left",
            va="center",
            fontsize=10,
            color="black"
        )

    n_sites = [
        df.loc[df["photo_pathway"] == g, "sitename"].nunique()
        for g in GROUPS
    ]

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f"{g} (n={n})" for g, n in zip(GROUPS, n_sites)])

    ax.set_ylabel("Maximum Mean Monthly Temperature (°C)")
    ax.set_title(
        "Hottest-Month Temperature by Photosynthetic Pathway Class",
    )

    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)

    print(f"[OK] Wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()