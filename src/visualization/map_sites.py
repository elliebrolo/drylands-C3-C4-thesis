#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

# Static map
import matplotlib.pyplot as plt

# World basemap + points
import geopandas as gpd

# Interactive map
import folium


# ----------------------------
# Paths
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # assumes src/visualization/this_file.py
IN_CSV = PROJECT_ROOT / "outputs" / "sites" / "100dom_photosynthesis_labels.csv"

OUT_DIR = PROJECT_ROOT / "outputs" / "figures"
OUT_HTML = OUT_DIR / "site_locations_map.html"
OUT_PNG = OUT_DIR / "site_locations_map.png"
OUT_PNG_NA  = OUT_DIR / "north_america_map.png"


# ----------------------------
# Styling
# ----------------------------
ALLOWED_LABELS = {"C3", "C4", "Mixed"}

# Color choices (colorblind-friendly-ish defaults; adjust if you have thesis palette)
COLOR_MAP_HEX: Dict[str, str] = {
    "C3": "#1b9e77",    # teal/green
    "C4": "#d95f02",    # orange
    "Mixed": "#7570b3", # purple
}

# Folium also accepts named colors; we’ll use hex for consistency
POINT_RADIUS = 4

# North America view window (adjust if you want tighter)
def compute_padded_bounds(df, pad_deg=2.0):
    return {
        "min_lon": df["lon"].min() - pad_deg,
        "max_lon": df["lon"].max() + pad_deg,
        "min_lat": df["lat"].min() - pad_deg,
        "max_lat": df["lat"].max() + pad_deg,
    }


def ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def subset_bbox(df: pd.DataFrame, bounds: Dict[str, float]) -> pd.DataFrame:
    return df[
        df["lon"].between(bounds["min_lon"], bounds["max_lon"])
        & df["lat"].between(bounds["min_lat"], bounds["max_lat"])
    ].copy()


def load_sites(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"sitename", "lat", "lon", "photo_pathway"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {sorted(missing)}")

    # Clean coords
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])

    # Valid ranges
    df = df[df["lat"].between(-90, 90) & df["lon"].between(-180, 180)]

    # Enforce labels
    df["photo_pathway"] = df["photo_pathway"].astype(str).str.strip()
    bad = sorted(set(df["photo_pathway"].unique()) - ALLOWED_LABELS)
    if bad:
        raise ValueError(
            f"Unexpected photo_pathway values: {bad}. "
            f"Expected only: {sorted(ALLOWED_LABELS)}"
        )

    return df


def add_folium_legend(m: folium.Map, title: str = "Photo pathway") -> None:
    # Simple fixed-position HTML legend
    items = "".join(
        f"""
        <div style="display:flex;align-items:center;margin-bottom:6px;">
          <div style="width:12px;height:12px;background:{COLOR_MAP_HEX[k]};border:1px solid #333;margin-right:8px;"></div>
          <div style="font-size:12px;">{k}</div>
        </div>
        """
        for k in ["C3", "C4", "Mixed"]
    )
    legend_html = f"""
    <div style="
      position: fixed;
      bottom: 30px; left: 30px;
      z-index: 9999;
      background: white;
      padding: 10px 12px;
      border: 1px solid #666;
      border-radius: 6px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.2);
      ">
      <div style="font-weight:600;font-size:13px;margin-bottom:8px;">{title}</div>
      {items}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


def make_interactive_map(df: pd.DataFrame, out_html: Path, title: str, bounds: Dict[str, float] | None = None) -> None:
    ensure_parent(out_html)

    if bounds is not None:
        df_use = subset_bbox(df, bounds)
        # center on bbox midpoint for consistent framing
        center = [
            (bounds["min_lat"] + bounds["max_lat"]) / 2,
            (bounds["min_lon"] + bounds["max_lon"]) / 2,
        ]
        zoom_start = 3
    else:
        df_use = df
        center = [float(df["lat"].mean()), float(df["lon"].mean())]
        zoom_start = 2

    m = folium.Map(
        location=center,
        zoom_start=zoom_start,
        tiles="CartoDB positron",
        control_scale=True,
    )

    for _, r in df_use.iterrows():
        label = r["photo_pathway"]
        color = COLOR_MAP_HEX[label]

        popup_lines = [
            f"<b>sitename:</b> {r['sitename']}",
            f"<b>photo_pathway:</b> {label}",
        ]
        if "koeppen_geiger" in df_use.columns:
            popup_lines.append(f"<b>koeppen_geiger:</b> {r.get('koeppen_geiger', '')}")
        popup_lines.append(f"<b>lat, lon:</b> {float(r['lat']):.4f}, {float(r['lon']):.4f}")

        folium.CircleMarker(
            location=(float(r["lat"]), float(r["lon"])),
            radius=POINT_RADIUS,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            weight=1,
            tooltip=r["sitename"],
            popup=folium.Popup("<br/>".join(popup_lines), max_width=320),
        ).add_to(m)

    add_folium_legend(m, title="Photo pathway")
    m.save(str(out_html))
    print(f"Wrote {title}: {out_html}")


def make_static_map_facets(
    df: pd.DataFrame,
    out_png: Path,
    title: str,
    bounds: Dict[str, float] | None = None,
) -> None:
    """
    Small multiples (facets) by photo_pathway: C3 / C4 / Mixed.
    Produces a single PNG with 3 panels to avoid cross-class overlap.
    """
    ensure_parent(out_png)

    world = gpd.read_file(
        "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
    )

    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )

    if bounds is not None:
        gdf_use = gdf[
            gdf["lon"].between(bounds["min_lon"], bounds["max_lon"])
            & gdf["lat"].between(bounds["min_lat"], bounds["max_lat"])
        ].copy()
        xlim = (bounds["min_lon"], bounds["max_lon"])
        ylim = (bounds["min_lat"], bounds["max_lat"])
    else:
        gdf_use = gdf
        xlim = (-180, 180)
        ylim = (-60, 85)

    labels = ["C3", "C4", "Mixed"]

    # Taller figure for readability; 3 columns
    fig, axes = plt.subplots(
        nrows=1, ncols=3, figsize=(16, 7), sharex=True, sharey=True
    )

    # Marker size tuned a bit larger for facets
    ms = 28 if bounds else 22

    for ax, lab in zip(axes, labels):
        # Basemap
        world.plot(ax=ax, color="white", edgecolor="0.6", linewidth=0.6)

        sub = gdf_use[gdf_use["photo_pathway"] == lab]
        if len(sub) > 0:
            sub.plot(
                ax=ax,
                markersize=ms,
                color=COLOR_MAP_HEX[lab],
                alpha=0.85,
                linewidth=0,
            )

        ax.set_title(f"{lab}", fontsize=11)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

        # Grid + axis labels kept light for cartographic cleanliness
        ax.grid(True, linewidth=0.4, alpha=0.35)
        ax.set_xlabel("Longitude")
        if ax is axes[0]:
            ax.set_ylabel("Latitude")
        else:
            ax.set_ylabel("")


    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    print(f"Wrote faceted static: {out_png}")

def make_static_map(
    df: pd.DataFrame,
    out_png: Path,
    title: str,
    bounds: Dict[str, float] | None = None,
) -> None:
    ensure_parent(out_png)

    world = gpd.read_file(
        "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
    )

    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )

    if bounds is not None:
        gdf_use = gdf[
            gdf["lon"].between(bounds["min_lon"], bounds["max_lon"])
            & gdf["lat"].between(bounds["min_lat"], bounds["max_lat"])
        ].copy()
    else:
        gdf_use = gdf

    fig, ax = plt.subplots(figsize=(12, 6))
    world.plot(ax=ax, color="white", edgecolor="0.6", linewidth=0.6)

    for label in ["C3", "C4", "Mixed"]:
        sub = gdf_use[gdf_use["photo_pathway"] == label]
        if len(sub) == 0:
            continue
        sub.plot(
            ax=ax,
            markersize=35 if bounds else 30,
            color=COLOR_MAP_HEX[label],
            label=label,
            alpha=0.85,
            linewidth=0,
        )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.4, alpha=0.4)

    if bounds is not None:
        ax.set_xlim(bounds["min_lon"], bounds["max_lon"])
        ax.set_ylim(bounds["min_lat"], bounds["max_lat"])
    else:
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 85)

    leg = ax.legend(title="Photo pathway", loc="lower left", frameon=True)
    leg.get_frame().set_alpha(0.95)

    plt.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    print(f"Wrote static: {out_png}")


def main() -> None:
    df = load_sites(IN_CSV) 
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # filter to USA (or NA) first
    df_usa = df[
        df["lon"].between(-125, -66)
        & df["lat"].between(24, 55)
    ].copy()

    NA_BOUNDS = compute_padded_bounds(df_usa)

    # Global
    make_interactive_map(df, OUT_HTML, "interactive global map")
    make_static_map(
        df,
        OUT_PNG,
        "Global Distribution of Study Sites by Photosynthetic Pathway",
    )

    # North America faceted static
    make_static_map_facets(
        df,
        OUT_PNG_NA,
        "North America Distribution of Study Sites by Photosynthetic Pathway",
        bounds=NA_BOUNDS,
    )


if __name__ == "__main__":
    main()
