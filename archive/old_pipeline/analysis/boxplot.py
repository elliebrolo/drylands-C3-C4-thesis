"""
Boxplots of MAT and MAP by Photosynthetic Group

Purpose:
Visualize how mean annual temperature (MAT) and mean annual precipitation (MAP)
differ across photosynthetic-type groups (C3-dominant, C4-dominant, Mixed, Unknown).

Input:
    ./output/site_metrics.csv  (produced by phenology_plots.py)

Output:
    ./output/boxplot_mat_map.png  – static combined figure
"""

import os 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUT_DIR = "./output"
METRICS_PATH = os.path.join(OUT_DIR, "site_metrics.csv")

def plot_boxplots():
    if not os.path.exists(METRICS_PATH):
        raise FileNotFoundError(f"{METRICS_PATH} not found. Run phenology_plots.py first.")
    
    df = pd.read_csv(METRICS_PATH)
    if df.empty:
        raise ValueError("site_metrics.csv is empty – no data to plot.")

    # Data columns needed for boxplots
    cols = ["Photosynthetic_Type", "MAT", "MAP"]
    df = df[cols].dropna()

     # Set consistent order for groups
    order = ["C3-dominant", "C4-dominant", "Mixed", "Unknown"]
    df["Photosynthetic_Type"] = pd.Categorical(df["Photosynthetic_Type"], categories=order, ordered=True)

    # Style
    sns.set(style="whitegrid", palette="Set2", context="talk")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # --- MAT Boxplot ---
    sns.boxplot(
        data=df,
        x="Photosynthetic_Type",
        y="MAT",
        whis=[0, 100],
        ax=axes[0],
        order=order,
        linewidth=1.2,
        fliersize=3,
    )
    sns.stripplot(
        data=df,
        x="Photosynthetic_Type",
        y="MAT",
        ax=axes[0],
        order=order,
        color="black",
        alpha=0.4,
        size=3,
        jitter=True,
    )
    axes[0].set_title("Mean Annual Temperature (°C)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("MAT (°C)")

    # --- MAP Boxplot ---
    sns.boxplot(
        data=df,
        x="Photosynthetic_Type",
        y="MAP",
        ax=axes[1],
        order=order,
        linewidth=1.2,
        fliersize=3,
    )
    sns.stripplot(
        data=df,
        x="Photosynthetic_Type",
        y="MAP",
        ax=axes[1],
        order=order,
        color="black",
        alpha=0.4,
        size=3,
        jitter=True,
    )
    axes[1].set_title("Mean Annual Precipitation (mm)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("MAP (mm)")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "boxplot_mat_map.png")
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"✅ Saved {out_path}")

if __name__ == "__main__":
    plot_boxplots()