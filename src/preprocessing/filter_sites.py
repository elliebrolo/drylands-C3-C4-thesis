#!/usr/bin/env python3
from __future__ import annotations

import json
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import geopandas as gpd
from shapely.geometry import Point


# -----------------------------
# Helpers
# -----------------------------
def norm_str(x: Any) -> str:
    """
    Normalize strings coming from JSON fields.
    Returns "" for None, "null", "None", "nan", and whitespace-only strings.
    """
    if x is None:
        return ""
    s = str(x).strip()
    if s.lower() in {"", "none", "null", "nan"}:
        return ""
    return s


def safe_relpath(p: Path, project_root: Path) -> str:
    """
    Prefer a short relative path (portable) but fall back to absolute if needed.
    """
    try:
        return str(p.relative_to(project_root))
    except Exception:
        return str(p)


# -----------------------------
# PhenoCam metadata parsing
# -----------------------------
@dataclass(frozen=True)
class Site:
    sitename: str
    lat: float
    lon: float
    meta_path: Path
    primary_veg_type: str = "N.L."
    dominant_species: str = "unknown"
    koeppen_geiger: str = ""


def find_meta_json_files(data_dir: Path) -> List[Path]:
    return sorted(data_dir.rglob("*_meta.json"))


def load_site_from_meta_json(meta_path: Path) -> Optional[Site]:
    """
    Parses a PhenoCam *_meta.json file with structure:

    {
      ...,
      "phenocam_site": {
        "sitename": "...",
        "lat": ...,
        "lon": ...,
        "primary_veg_type": "...",
        "dominant_species": "...",
        "koeppen_geiger": "..."
      }
    }
    """
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None

    ps = obj.get("phenocam_site")
    if not isinstance(ps, dict):
        return None

    sitename = norm_str(ps.get("sitename"))
    if not sitename:
        sitename = meta_path.name.replace("_meta.json", "")

    lat = ps.get("lat")
    lon = ps.get("lon")
    if lat is None or lon is None:
        return None

    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None

    primary = norm_str(ps.get("primary_veg_type"))
    if primary == "":
        primary = "N.L."

    dom = norm_str(ps.get("dominant_species"))
    if dom == "":
        dom = "unknown"

    kg = norm_str(ps.get("koeppen_geiger"))

    return Site(
        sitename=str(sitename),
        lat=lat_f,
        lon=lon_f,
        meta_path=meta_path,
        primary_veg_type=primary,
        dominant_species=dom,
        koeppen_geiger=kg,
    )


# -----------------------------
# Spatial filtering: point-in-polygon (drylands)
# -----------------------------
def sites_to_geodataframe(sites: List[Site], project_root: Path) -> gpd.GeoDataFrame:
    rows = []
    for s in sites:
        rows.append(
            {
                "sitename": s.sitename,
                "lat": s.lat,
                "lon": s.lon,
                "primary_veg_type": s.primary_veg_type,
                "dominant_species": s.dominant_species,
                "koeppen_geiger": s.koeppen_geiger,
                "meta_json": safe_relpath(s.meta_path, project_root),
                "geometry": Point(s.lon, s.lat),  # lon/lat in EPSG:4326
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def filter_sites_by_drylands(
    data_dir: Path,
    drylands_shp: Path,
    project_root: Path,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Returns:
      - rows: site rows inside drylands polygons (including unknown dominant_species)
      - unknown_species_sites: list of sitenames where dominant_species == "unknown"
    """
    meta_files = find_meta_json_files(data_dir)

    sites: List[Site] = []
    for p in meta_files:
        s = load_site_from_meta_json(p)
        if s is not None:
            sites.append(s)

    if not sites:
        return [], []

    sites_gdf = sites_to_geodataframe(sites, project_root)

    drylands_gdf = gpd.read_file(drylands_shp)
    if drylands_gdf.crs is None:
        raise ValueError("Drylands shapefile has no CRS (.prj). Cannot safely intersect.")

    sites_gdf = sites_gdf.to_crs(drylands_gdf.crs)

    joined = gpd.sjoin(
        sites_gdf,
        drylands_gdf[["geometry"]],
        how="inner",
        predicate="intersects",
    )

    joined = joined.drop_duplicates(subset=["sitename", "meta_json"])

    unknown_species_sites = sorted(
        joined.loc[joined["dominant_species"] == "unknown", "sitename"].astype(str).unique().tolist()
    )

    out_cols = [
        "sitename",
        "lat",
        "lon",
        "primary_veg_type",
        "dominant_species",
        "koeppen_geiger",
        "meta_json",
    ]
    rows = joined[out_cols].to_dict(orient="records")
    return rows, unknown_species_sites


# -----------------------------
# Output
# -----------------------------
def write_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sitename",
        "lat",
        "lon",
        "primary_veg_type",
        "dominant_species",
        "koeppen_geiger",
        "meta_json",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    # Your layout: data/ (no data/raw/phenocam)
    data_dir = project_root / "data/raw/phenocamSites"

    drylands_shp = (
        project_root
        / "masks"
        / "UNCCD_CBD_2014"
        / "drylands_UNCCD_CBD_july2014.shp"
    )

    out_csv = project_root / "outputs" / "sites" / "polygon_filtered.csv"

    if not data_dir.exists():
        raise FileNotFoundError(f"Missing data folder: {data_dir}")
    if not drylands_shp.exists():
        raise FileNotFoundError(f"Missing drylands shapefile: {drylands_shp}")

    rows, unknown_species_sites = filter_sites_by_drylands(
        data_dir=data_dir,
        drylands_shp=drylands_shp,
        project_root=project_root,
    )

    # Remove unknown dominant species sites from CSV output
    filtered_rows = [r for r in rows if r["dominant_species"] != "unknown"]

    write_csv(filtered_rows, out_csv)

    print(f"Kept {len(filtered_rows)} sites inside UNCCD drylands polygons with known dominant species.")
    print(f"Excluded {len(unknown_species_sites)} sites with unknown dominant species.")
    print(f"Wrote: {out_csv}")

    # Print excluded site names
    if unknown_species_sites:
        print("Sites excluded due to unknown dominant_species:")
        for name in unknown_species_sites:
            print(f"  - {name}")


if __name__ == "__main__":
    main()