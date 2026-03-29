#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


# ----------------------------
# Paths
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # assumes src/preprocessing/this_file.py

IN_CSV = PROJECT_ROOT / "outputs" / "sites" / "100dom_photosynthesis_labels.csv"

# Where the "real" metadata lives (your note)
RAW_META_DIR = PROJECT_ROOT / "data" / "raw" / "phenocamSites"

# Output: write a new enriched file (safer), and optionally overwrite original
OUT_ENRICHED = PROJECT_ROOT / "data" / "processed" / "100dom_metadata.csv"
OVERWRITE_ORIGINAL = False  # set True if you want to overwrite IN_CSV


# ----------------------------
# Fields to extract
# ----------------------------
META_FIELDS = [
    "long_name",
    "elevation",
    "date_start",
    "date_end",
    "active",
    "nimage",
    "flux_data",
    "camera_orientation",
]


def ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_site_block(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Your example shows:
      { "phenocam_site": { ...fields... } }

    This returns that inner dict if present, else returns meta itself
    (in case some files are stored differently).
    """
    if isinstance(meta, dict) and "phenocam_site" in meta and isinstance(meta["phenocam_site"], dict):
        return meta["phenocam_site"]
    return meta


def get_field(site_block: Dict[str, Any], key: str) -> Optional[Any]:
    val = site_block.get(key)
    if val is None:
        return None
    return val


def main() -> None:
    if not IN_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {IN_CSV}")

    df = pd.read_csv(IN_CSV)

    required = {"sitename", "meta_json"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {IN_CSV.name}: {sorted(missing)}")

    # Add empty columns up front (so order is stable)
    for col in META_FIELDS:
        if col not in df.columns:
            df[col] = pd.NA

    # Optional: also update meta_json to the corrected raw path used for lookup
    # This makes the file self-consistent going forward.
    corrected_meta_paths = []

    missing_files = []
    parse_errors = []

    for i, row in df.iterrows():
        meta_json_str = str(row["meta_json"]).strip()

        # Extract the filename from whatever is in meta_json (e.g., data/foo_meta.json)
        filename = Path(meta_json_str).name
        corrected_path = RAW_META_DIR / filename
        corrected_meta_paths.append(str(corrected_path.relative_to(PROJECT_ROOT)) if corrected_path.exists() else str(corrected_path))

        if not corrected_path.exists():
            missing_files.append((row["sitename"], filename, str(corrected_path)))
            continue

        try:
            meta = load_json(corrected_path)
            site_block = extract_site_block(meta)

            for col in META_FIELDS:
                df.at[i, col] = get_field(site_block, col)

        except Exception as e:
            parse_errors.append((row["sitename"], str(corrected_path), repr(e)))
            continue

    # Update meta_json column to corrected paths (recommended)
    df["meta_json"] = corrected_meta_paths

    # Write output
    ensure_parent(OUT_ENRICHED)
    df.to_csv(OUT_ENRICHED, index=False)
    print(f"Wrote enriched CSV: {OUT_ENRICHED}")

    # Optional overwrite
    if OVERWRITE_ORIGINAL:
        df.to_csv(IN_CSV, index=False)
        print(f"Overwrote original CSV: {IN_CSV}")

    # Diagnostics
    if missing_files:
        print("\nWARNING: Missing metadata JSON files for these rows:")
        for sitename, filename, path in missing_files:
            print(f"  - {sitename}: expected {path} (from filename {filename})")

    if parse_errors:
        print("\nWARNING: Failed to parse some metadata JSON files:")
        for sitename, path, err in parse_errors:
            print(f"  - {sitename}: {path} -> {err}")

    print("\nDone.")


if __name__ == "__main__":
    main()
