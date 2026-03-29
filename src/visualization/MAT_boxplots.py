#!/usr/bin/env python3
"""
Plot mean annual temperature (MAT) by Photosynthetic Pathway Class class.

Input:
    outputs/sites/site_climate_model_table.csv

Output:
    outputs/figures/mat_by_photo_pathway_boxplot.png
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def main():
    in_csv = Path("outputs/sites/100dom_site_climate_model_table.csv")
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "mat_boxplot.png"

    df = pd.read_csv(in_csv)

    required_cols = {"photo_pathway", "MAT_c"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Keep only the target classes and clean labels
    df = df.copy()
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()

    label_map = {
        "C3": "C3",
        "C4": "C4",
        "mixed": "Mixed",
        "Mixed": "Mixed",
    }
    df["photo_pathway_std"] = df["photo_pathway"].map(label_map)
    df = df[df["photo_pathway_std"].isin(["C3", "C4", "Mixed"])].copy()

    # Drop missing MAT values
    df["MAT_c"] = pd.to_numeric(df["MAT_c"], errors="coerce")
    df = df.dropna(subset=["MAT_c"])

    order = ["C3", "C4", "Mixed"]
    colors = {
        "C3": "#49b39c",
        "C4": "#e58a3a",
        "Mixed": "#8c83c6",
    }

    grouped = [df.loc[df["photo_pathway_std"] == g, "MAT_c"].values for g in order]
    counts = {g: int((df["photo_pathway_std"] == g).sum()) for g in order}
    means = {g: df.loc[df["photo_pathway_std"] == g, "MAT_c"].mean() for g in order}

    fig, ax = plt.subplots(figsize=(10, 7), dpi=200)

    bp = ax.boxplot(
        grouped,
        positions=np.arange(1, len(order) + 1),
        widths=0.3,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=2),
        boxprops=dict(linewidth=1.2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )

    for patch, g in zip(bp["boxes"], order):
        patch.set_facecolor(colors[g])
        patch.set_alpha(0.7)
        patch.set_edgecolor("black")

    # Jittered site points
    rng = np.random.default_rng(42)
    for i, g in enumerate(order, start=1):
        vals = df.loc[df["photo_pathway_std"] == g, "MAT_c"].values
        x_jitter = rng.uniform(i - 0.06, i + 0.06, size=len(vals))
        ax.scatter(
            x_jitter,
            vals,
            s=22,
            color="gray",
            alpha=0.5,
            zorder=2,
            linewidths=0
        )

    # Mean dots + labels
    for i, g in enumerate(order, start=1):
        mean_val = means[g]
        ax.scatter(i, mean_val, s=45, color="black", zorder=4)
        ax.text(
            i + 0.16,
            mean_val + 0.02,
            f"{mean_val:.1f}°C",
            fontsize=12,
            va="center",
            ha="left",
            color="black"
        )

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([f"{g} (n={counts[g]})" for g in order], fontsize=13)

    ax.set_ylabel("Mean Annual Temperature (°C)", fontsize=14)
    ax.set_title("Mean Annual Temperature by Photosynthetic Pathway Class", fontsize=18, pad=10)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.show()

    print(f"[OK] Saved figure to: {out_png}")


if __name__ == "__main__":
    main()