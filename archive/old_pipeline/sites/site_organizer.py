from __future__ import annotations
import os
import json
import shutil
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple, FrozenSet
'''
'''

# -------------------------------
# 1) CONSTANTS & CONFIGURATIONS
# -------------------------------
SRC_DIR = "./data"               # Source directory = folder containing the raw files to be organized
DST_DIR = "./organized_data"     # Destination directory = folder holding structured subfolfolders, one per site (ex. ./organized_data/ABBY-WS2/metadata/…) used by later steps in the pipeline
OUT_DIR = "./output"
RAW_SPECIES_JSON = "./output/raw_species.json" # Path of the main output file that will be updated at each step. Lists all unique species extracted from the metadata files (created afterrunning extract_species_names()).
SITES_LIST_TXT = os.path.join(OUT_DIR, "sites_of_interest.txt")

# Setup commands to ensure output directories exist
os.makedirs(DST_DIR, exist_ok=True)
os.makedirs(os.path.dirname(RAW_SPECIES_JSON), exist_ok=True)

# Filters for sites of interest
ECOS = {"9", "10", "12"} # 9=Great Plains, 10=North American Deserts, 12=Southern Semi-Arid Highlands
KOPPEN = {"BSH", "BSK", "BWH", "BWK", "Csb", "Aw", "As" } # B=Dry, S=Steppe, W=Desert, H=Hot, K=Cold
IGBP = {}
WWF = {"2", "7", "8", "10", "12", "13"} # 2=Deserts, 7=Temperate Grasslands, 8=Tropical Grasslands, 10=Savannas, 12=Mediterranean, 13=Montane Grasslands

# Dictionary defining the mapping between folder names and file suffixes
CATEGORIES:  Dict[str, Tuple[str, ...]] = {
    "metadata": ["_meta.json", "_meta.txt"],
    "camera_ndvistats": ["ndvi_roistats.csv"], 
    "ndvi_summaries": ["ndvi_1day.csv", "ndvi_3day.csv"], 
    "roistats": ["roistats.csv"],
    "roi_color_timeseries": ["_1day.csv", "_3day.csv", "roi.csv"],
    "phenological_transitions": ["transition_dates.csv", "simplified_transition_dates.csv"],
    "mask": [".tif"]
}

# -------------------------------
# 2)  CONFIG DATACLASS
# -------------------------------
@dataclass(frozen=True)
class OrgConfig:
    src_dir: str = SRC_DIR
    dst_dir: str = DST_DIR
    out_dir: str = OUT_DIR
    categories: Dict[str, Tuple[str, ...]] = lambda: dict(CATEGORIES)
    ecos: FrozenSet[str] = field(default_factory=lambda: frozenset(ECOS))
    koppen: FrozenSet[str] = field(default_factory=lambda: frozenset(KOPPEN))
    wwf: FrozenSet[str] = field(default_factory=lambda: frozenset(WWF))
    dry_run: bool = False
    force: bool = False  # if True, re-copy even if dst has content

# -------------------------------
# 4) SMALL PURE HELPERS
# -------------------------------
def _load_json(path: str) -> dict:
    """
    Read a JSON file and return a Python dict.

    Pure helper; raises on malformed JSON or missing file.
    """
    with open(path, "r") as f:
        return json.load(f)

def _iter_meta_files(src_dir: str) -> Iterable[str]:
    """
    Yield absolute paths to all `*_meta.json` files under `src_dir`.
    """
    for name in os.listdir(src_dir):
        if name.endswith("_meta.json"):
            yield os.path.join(src_dir, name)

def _categorize_file(filename: str, categories: Dict[str, Tuple[str, ...]]) -> str | None:
    """
    Return the category subfolder name for a filename, or None if no match.

    Uses simple suffix matching against the provided `categories` map.
    """
    for subdir, suffixes in categories.items():
        if any(filename.endswith(suf) for suf in suffixes):
            return subdir
    return None

def _site_prefix_from_meta(filename: str) -> str:
    """
    Extract the site prefix from a metadata filename.

    Example
    -------
    "arm-sgp_meta.json" → "arm-sgp"
    """
    base = os.path.basename(filename)
    return base.replace("_meta.json", "")

# -------------------------------
# 5) FILTER LOGIC
# -------------------------------
def is_site_of_interest(metadata_path: str, cfg: OrgConfig = OrgConfig()) -> bool:
    """
    Return True if the site matches ANY filter (ecoregion, Köppen, or WWF).

    Parameters
    ----------
    metadata_path : str
        Absolute/relative path to a `*_meta.json` file.
    cfg : OrgConfig
        Configuration container (paths, filters, flags).

    Returns
    -------
    bool
        True if selected, False otherwise.
    """
    data = _load_json(metadata_path)
    site = data.get("phenocam_site", {})
    eco = str(site.get("ecoregion", "")).strip()
    kop = str(site.get("koeppen_geiger", "")).strip().upper()
    wwf = str(site.get("wwf_biome", "")).strip()
    print(f"Checking {os.path.basename(metadata_path)} => ecoregion={eco}, koppen={kop}, wwf={wwf}")
    return (eco in cfg.ecos) or (kop in cfg.koppen) or (wwf in cfg.wwf)

# -------------------------------
# 6) Discovery utilities
# -------------------------------
def collect_site_prefixes_and_names(cfg: OrgConfig = OrgConfig()) -> Tuple[List[str], List[str]]:
    """
    Scan `cfg.src_dir` for candidate sites and return (prefixes, human_names).

    Performs filtering via `is_site_of_interest` and extracts display names
    from `"phenocam_site.site"` in each metadata file (fallback: prefix).
    """
    prefixes: List[str] = []
    names: List[str] = []
    for meta_path in _iter_meta_files(cfg.src_dir):
        if is_site_of_interest(meta_path, cfg):
            prefix = _site_prefix_from_meta(meta_path)
            prefixes.append(prefix)
            data = _load_json(meta_path)
            site_name = data.get("phenocam_site", {}).get("site", prefix)
            names.append(site_name)
    return prefixes, names

def write_sites_list(names: Iterable[str], out_path: str = SITES_LIST_TXT) -> None:
    """
    Write sorted site display names (one per line) to `out_path`.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for name in sorted(names):
            f.write(f"{name}\n")
    print(f"📄 Site names written to {out_path}")


# -------------------------------
# 7) Filesystem ops
# -------------------------------
def _ensure_site_structure(dst_root: str, site_prefix: str, categories: Dict[str, Tuple[str, ...]]) -> str:
    """
    Create `<dst_root>/<site_prefix>/` and all category subfolders (idempotent).

    Returns the absolute path to the site root folder.
    """
    site_dst = os.path.join(dst_root, site_prefix)
    os.makedirs(site_dst, exist_ok=True)
    for sub in categories:
        os.makedirs(os.path.join(site_dst, sub), exist_ok=True)
    return site_dst

def _copy_one_site(prefix: str, cfg: OrgConfig) -> Tuple[bool, int]:
    """
    Copy all files for `prefix` into the organized structure.

    Files are matched by filename prefix `^{prefix}(_|$)`, routed into
    subfolders using `_categorize_file`. If a file doesn’t match any
    category, it is placed at the site root.

    Parameters
    ----------
    prefix : str
        Site prefix (e.g., "arm-sgp").
    cfg : OrgConfig
        Configuration container (paths, filters, flags).

    Returns
    -------
    (has_ndvi_stats, n_files_copied) : Tuple[bool, int]
        Whether any file landed in "camera_ndvistats",
        and the number of files copied for this site.
    """
    site_dst = _ensure_site_structure(cfg.dst_dir, prefix, cfg.categories)
    ndvi_present = False
    copied = 0

    for fname in os.listdir(cfg.src_dir):
        if not re.match(rf"^{re.escape(prefix)}(_|$)", fname):
            continue
        src_path = os.path.join(cfg.src_dir, fname)
        sub = _categorize_file(fname, cfg.categories)
        dst_path = os.path.join(site_dst, sub, fname) if sub else os.path.join(site_dst, fname)

        if sub == "camera_ndvistats":
            ndvi_present = True

        if os.path.exists(dst_path) and not cfg.force:
            # already copied; skip unless forcing overwrite
            continue

        if cfg.dry_run:
            print(f"[dry-run] copy {src_path} -> {dst_path}")
        else:
            shutil.copy(src_path, dst_path)
        copied += 1

    return ndvi_present, copied


# -------------------------------
# 8) High-level tasks
# -------------------------------
def organize_site_data(cfg: OrgConfig = OrgConfig()) -> None:
    """
    Orchestrate site discovery, site list writing, and file organization.

    - Discovers filtered sites via `collect_site_prefixes_and_names`.
    - Always writes `sites_of_interest.txt`.
    - Skips heavy copying if the destination already contains files,
      unless `cfg.force` is True.
    """
    prefixes, names = collect_site_prefixes_and_names(cfg)

    total_sites = len(prefixes)
    print(f"🌍 Total sites of interest found: {total_sites}")
    if total_sites == 0:
        print("⚠️ No matching sites found. Check your filter criteria (ECO/Koppen/WWF).")
        return

    print(f"Found {total_sites} sites of interest: {prefixes}")
    write_sites_list(names, SITES_LIST_TXT)

    # Skip heavy I/O if already organized and not forcing
    if (os.path.exists(cfg.dst_dir) and os.listdir(cfg.dst_dir)) and not cfg.force:
        print(f"✅ Skipping file organization: {cfg.dst_dir} already populated.")
        return

    ndvi_stats_count = 0
    organized_site_count = 0
    total_copied = 0

    for prefix in prefixes:
        ndvi_present, n_copied = _copy_one_site(prefix, cfg)
        organized_site_count += 1
        total_copied += n_copied
        if ndvi_present:
            ndvi_stats_count += 1

    print("✅ Files organized by site into:", cfg.dst_dir)
    print(f"📁 Number of organized sites: {organized_site_count}")
    print(f"📦 Total files copied: {total_copied}")
    print(f"📊 Sites with camera_ndvistats files: {ndvi_stats_count}")


def extract_species_names(cfg: OrgConfig = OrgConfig()) -> None:
    """
    Parse and deduplicate `dominant_species` from each organized site’s metadata,
    and write a cleaned list to `RAW_SPECIES_JSON`.

    Behavior
    --------
    - Skips early if `RAW_SPECIES_JSON` already exists and is non-empty.
    - Walks `./organized_data/<site>/metadata/` for `*_meta.json` files.
    - Extracts `phenocam_site.dominant_species`, which may contain delimiters
      (`;`, `,`, `and`, `or`, `/`) and optional common names in parentheses.
    - Produces a list of unique species dicts:
        {"name": "<canonical scientific name>", "extra_info": "<optional>"}
      and writes them to JSON for downstream mapping to TRY IDs.
    """
    os.makedirs(cfg.out_dir, exist_ok=True)
    if os.path.exists(RAW_SPECIES_JSON) and os.path.getsize(RAW_SPECIES_JSON) > 0:
        print(f"✅ Skipping species extraction: {RAW_SPECIES_JSON} already populated.")
        return

    species_dict: Dict[str, dict] = {}
    for site in os.listdir(cfg.dst_dir):
        meta_dir = os.path.join(cfg.dst_dir, site, "metadata")
        if not os.path.isdir(meta_dir):
            continue
        for fname in os.listdir(meta_dir):
            if not fname.endswith("_meta.json"):
                continue
            data = _load_json(os.path.join(meta_dir, fname))
            species_field = data.get("phenocam_site", {}).get("dominant_species", "")
            if not species_field:
                continue

            # Split on common separators and conjunctions
            parts = re.split(r"[;,]|\\band\\b|\\bor\\b|/", species_field, flags=re.IGNORECASE)
            for raw in parts:
                s = raw.strip()
                if not s:
                    continue
                # Capture "Name (optional extra)" → name + extra_info
                m = re.match(r"^(.*?)\s*(?:\((.*?)\))?$", s)
                if not m:
                    continue
                name = m.group(1).strip()
                extra = m.group(2).strip() if m.group(2) else None

                # Skip obvious junk tokens
                if name.lower() in {"l.", "cf.", ""} or name.isdigit():
                    continue

                key = name.lower()
                if key in species_dict:
                    if extra and "extra_info" not in species_dict[key]:
                        species_dict[key]["extra_info"] = extra
                    continue

                species_dict[key] = {
                    "name": name,
                    **({"extra_info": extra} if extra and extra.lower() != name.lower() else {})
                }

    # Persist sorted, deduplicated list
    species_list = sorted(species_dict.values(), key=lambda x: x["name"].lower())
    with open(RAW_SPECIES_JSON, "w") as f:
        json.dump(species_list, f, indent=2)
    print(f"✅ Extracted {len(species_list)} unique species to {RAW_SPECIES_JSON}")


# -------------------------------
# 9) CLI (optional)
# -------------------------------
def _make_cli() -> OrgConfig:
    """
    Parse command-line arguments and return an `OrgConfig` instance.

    Flags
    -----
    --src   : override source directory (default: ./data)
    --dst   : override destination directory (default: ./organized_data)
    --out   : override output directory (default: ./output)
    --force : re-copy even if destination already contains files
    --dry-run : print planned actions without copying any file
    """
    import argparse
    p = argparse.ArgumentParser(description="Organize PhenoCam sites and extract species names.")
    p.add_argument("--src", default=SRC_DIR)
    p.add_argument("--dst", default=DST_DIR)
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--force", action="store_true", help="Re-copy even if dst already populated.")
    p.add_argument("--dry-run", action="store_true", help="Print actions without copying.")
    args = p.parse_args()
    return OrgConfig(src_dir=args.src, dst_dir=args.dst, out_dir=args.out, force=args.force, dry_run=args.dry_run)


# -------------------------------
# 10) Entrypoint
# -------------------------------
if __name__ == "__main__":
    # Running this module directly performs:
    #   1) site discovery + per-site file organization
    #   2) species extraction into RAW_SPECIES_JSON
    cfg = _make_cli()
    print("🔧 Running site organization & species extraction...")
    organize_site_data(cfg)
    extract_species_names(cfg)