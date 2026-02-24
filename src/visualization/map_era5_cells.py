''' Docstring for src.visualization.map_era5_cells

Generates a diagnostic map of ERA5 grid cells:
- Point = ERA5 cell center (from era5_lat_center, era5_lon_center)
- Color = n_unique_labels (1 = consistent pathway; 2–3 = mixed)
- Marker size = n_sites (how many sites share that cell)
- Saves a PNG to outputs/figures/era5_cells.png
'''
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box
from sklearn.cluster import DBSCAN


IN_CSV = Path("outputs/sites/site_to_era5_cell.csv")
OUT_DIR = Path("outputs/figures/era5_cells_panels")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ERA5_RES = 0.25
HALF = ERA5_RES / 2  # 0.125


def lon360_to_lon180(lon: float) -> float:
    """Convert [0,360) -> [-180,180)."""
    return float(((lon + 180.0) % 360.0) - 180.0)


def cell_polygons_lon180(lat_c: float, lon_c_360: float):
    """
    Build a 0.25° ERA5 cell polygon in lon[-180,180] space.
    Handles dateline crossing by splitting into two polygons if needed.
    """
    lon_c = lon360_to_lon180(lon_c_360)

    lon_min = lon_c - HALF
    lon_max = lon_c + HALF
    lat_min = lat_c - HALF
    lat_max = lat_c + HALF

    if lon_min < -180:
        left = box(-180, lat_min, lon_max, lat_max)
        right = box(180 + lon_min, lat_min, 180, lat_max)
        return [left, right]

    if lon_max > 180:
        left = box(lon_min, lat_min, 180, lat_max)
        right = box(-180, lat_min, lon_max - 360, lat_max)
        return [left, right]

    return [box(lon_min, lat_min, lon_max, lat_max)]


def try_load_world() -> gpd.GeoDataFrame | None:
    try:
        world_path = gpd.datasets.get_path("naturalearth_lowres")
        return gpd.read_file(world_path)
    except Exception:
        pass
    try:
        url = "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
        return gpd.read_file(url)
    except Exception:
        return None


def cluster_points(df: pd.DataFrame, eps_deg: float = 15.0, min_samples: int = 1) -> pd.Series:
    """
    Cluster ERA5 cell centers into regional groups using DBSCAN in (lat,lon) degrees.
    eps_deg ~ 15 groups distant regions (Europe vs NA vs Madagascar vs Hawaii).
    """
    X = np.column_stack([df["lat"].values, df["lon"].values])
    labels = DBSCAN(eps=eps_deg, min_samples=min_samples).fit_predict(X)
    return pd.Series(labels, index=df.index, name="cluster_id")


def plot_region(
    world: gpd.GeoDataFrame | None,
    gdf_cells: gpd.GeoDataFrame,
    title: str,
    out_png: Path,
    pad_deg: float = 6.0,
) -> None:
    """
    Plot a zoomed-in region around the provided cells with padding.
    """
    minx, miny, maxx, maxy = gdf_cells.total_bounds
    minx -= pad_deg
    maxx += pad_deg
    miny -= pad_deg
    maxy += pad_deg

    # Keep in sane bounds
    minx = max(-180, minx)
    maxx = min(180, maxx)
    miny = max(-90, miny)
    maxy = min(90, maxy)

    fig, ax = plt.subplots(figsize=(10, 6))

    if world is not None:
        world.plot(ax=ax, linewidth=0.6, edgecolor="0.65", facecolor="0.97")

    gdf_cells.plot(
        ax=ax,
        column="n_unique_labels",
        legend=True,
        alpha=0.50,
        linewidth=0.9,
        edgecolor="0.25",
        legend_kwds={"label": "n_unique_labels (pathway heterogeneity within ERA5 cell)"},
    )

    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim([minx, maxx])
    ax.set_ylim([miny, maxy])
    ax.grid(False)

    plt.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Missing input file: {IN_CSV}")

    df = pd.read_csv(IN_CSV)

    required = {"era5_lat_center", "era5_lon_center", "n_sites"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{IN_CSV} missing required columns: {sorted(missing)}")

    df = df.copy()
    df["lat"] = df["era5_lat_center"].astype(float)
    df["lon"] = df["era5_lon_center"].astype(float).map(lon360_to_lon180)

    if "n_unique_labels" not in df.columns:
        df["n_unique_labels"] = 1
    else:
        df["n_unique_labels"] = df["n_unique_labels"].fillna(1).astype(int)

    # Assign region clusters automatically
    df["cluster_id"] = cluster_points(df, eps_deg=15.0, min_samples=1)

    # Build polygons (rows can split if dateline-crossing)
    poly_rows = []
    for _, r in df.iterrows():
        polys = cell_polygons_lon180(r["lat"], float(r["era5_lon_center"]))
        for p in polys:
            poly_rows.append(
                {
                    "cluster_id": int(r["cluster_id"]),
                    "era5_cell_id": r.get("era5_cell_id", ""),
                    "n_sites": int(r["n_sites"]),
                    "n_unique_labels": int(r["n_unique_labels"]),
                    "geometry": p,
                }
            )

    gdf = gpd.GeoDataFrame(poly_rows, geometry="geometry", crs="EPSG:4326")

    world = try_load_world()
    if world is None:
        print("[WARN] Basemap not loaded; plotting cells only.")

    # Optional: global overview (useful for context)
    global_png = OUT_DIR / "era5_cells_global_overview.png"
    plot_region(
        world=world,
        gdf_cells=gdf,
        title="ERA5 grid cells containing PhenoCam sites (global overview)",
        out_png=global_png,
        pad_deg=0.0,
    )

    # Per-cluster zoomed maps
    cluster_ids = sorted(gdf["cluster_id"].unique())
    for cid in cluster_ids:
        gdf_c = gdf[gdf["cluster_id"] == cid]
        n_cells = len(gdf_c)

        out_png = OUT_DIR / f"era5_cells_cluster_{cid:02d}.png"
        title = f"ERA5 grid cells containing PhenoCam sites (region {cid:02d}, n={n_cells})"

        # Smaller pad if region is already small
        plot_region(world, gdf_c, title, out_png, pad_deg=6.0)

    print(f"[OK] Wrote {len(cluster_ids)} regional panel maps to: {OUT_DIR}")
    print(f"[OK] Global overview: {global_png}")


if __name__ == "__main__":
    main()
