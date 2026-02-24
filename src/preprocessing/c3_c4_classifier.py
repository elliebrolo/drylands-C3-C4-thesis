#!/usr/bin/env python3

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd


# ----------------------------
# Configuration
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # adjust if needed
SITES_CSV = PROJECT_ROOT / "outputs" / "sites" / "polygon_filtered.csv" #manually_filtered.csv

TRY_ACC = PROJECT_ROOT / "data" / "raw" / "species" / "TryAccSpecies.csv"
TRY_TRAITS = PROJECT_ROOT / "data" / "raw" / "species" / "speciesTRYData.csv"

OUT_SITES = PROJECT_ROOT / "outputs" / "sites" / "DELETEphotosynthesis_labels.csv"
OUT_UNMATCHED = PROJECT_ROOT / "outputs" / "species" / "2unmatched_AccSpeciesId.csv"
OUT_UNKNOWN_PATHWAY = PROJECT_ROOT / "outputs" / "species" / "unknown_pathway.csv"
OUT_LOOKUP_AUDIT = PROJECT_ROOT / "outputs" / "species" / "2lookup_audit.csv"

DOMINANCE_THRESHOLD = 0.60  # >= 60% => dominant, else Mixed

# Your manual fallback map (lowercased keys/values)
FALLBACK_MAP = {
    "pseudoroegneria spicata": "pseudoroegneria sp",
    "brachypodium rupestre": "brachypodium sp",
    "calylophus hartwegii.": "calylophus sp",
    "elymus trachycaulus": "elymus sp",
    "hesperostipa comata": "hesperostipa sp",
    "melilotus officinalis": "melilotus sp",
    "acacia constricta": "acacia constricta var. paucispina",
    "kochia scoparia": "kochia sp",
    "pascopyrum smithii": "pascopyrum sp",
    "xanthium gracile": "xanthium sp",
}


# ----------------------------
# Helpers
# ----------------------------
def ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def norm_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def strip_trailing_punct(s: str) -> str:
    return s.strip().strip(",").strip(";").strip(".")


def normalize_species_token(token: str) -> str:
    """
    Normalize a single dominant_species token (comma-separated in the CSV).
    Minimal normalization: case-insensitive, trim spaces/punct, remove obvious junk.
    Applies your fallback map.
    """
    t = norm_spaces(strip_trailing_punct(token))
    if not t:
        return ""

    # remove standalone author abbreviation like "L." if it's the entire token
    if re.fullmatch(r"[A-Za-z]\.", t):
        return ""

    low = t.lower()

    # apply fallback map (exact match on normalized lowercase)
    if low in FALLBACK_MAP:
        t = FALLBACK_MAP[low]
        t = norm_spaces(strip_trailing_punct(t))

    return t


def split_species_list(dominant_species: str) -> List[str]:
    # Tokens are separated ONLY by commas (per your spec)
    parts = [normalize_species_token(p) for p in dominant_species.split(",")]
    return [p for p in parts if p]


def split_species_list_raw_tokens(dominant_species: str) -> List[str]:
    """
    Returns the raw comma-separated tokens as they appear in manually_filtered.csv
    (trimmed only). This is for lookup_audit.csv "species" column.
    """
    if dominant_species is None:
        return []
    parts = [p.strip() for p in str(dominant_species).split(",")]
    return [p for p in parts if p]


def infer_primary_veg_type(species: Iterable[str]) -> str:
    """
    Heuristic using the species list only (since you want primary_veg_type based on the union list).
    Keep it simple + deterministic.
    """
    s = " ".join(sp.lower() for sp in species)

    # wetland cues
    if any(x in s for x in ["typha", "schoenoplectus", "bolboschoenus"]):
        return "WL"

    # forest/woodland cues (very rough)
    woody_genera = [
        "quercus",
        "pinus",
        "picea",
        "abies",
        "juniperus",
        "larix",
        "populus",
        "calocedrus",
        "arctostaphylos",
    ]
    if any(g in s for g in woody_genera):
        # distinguish evergreen needleleaf-ish vs deciduous broadleaf-ish only if obvious
        if any(g in s for g in ["pinus", "picea", "abies", "juniperus", "larix", "calocedrus"]):
            return "EN"
        if "quercus" in s or "populus" in s:
            return "DB"
        return "DB"

    # agriculture cues
    crops = ["zea", "triticum", "glycine", "oryza", "medicago", "brassica", "pisum", "cicer", "helianthus", "olea"]
    if any(c in s for c in crops):
        return "AG"

    # shrub cues (again rough)
    shrub_genera = ["artemisia", "larrea", "prosopis", "ephedra", "krascheninnikovia", "tamarix"]
    if any(g in s for g in shrub_genera):
        return "SH"

    # default grass/forb
    return "GR"


@dataclass(frozen=True)
class PathwayResult:
    clean: Optional[str]  # 'C3' or 'C4' or None
    raw: Optional[str]  # first raw OrigValueStr encountered (for diagnostics/audit)


# ----------------------------
# Build lookup dictionaries
# ----------------------------
def build_name_to_accid(try_acc_path: Path) -> Dict[str, int]:
    df = pd.read_csv(try_acc_path)
    # Normalize lookup key: lowercase + single spaces
    name_to_id: Dict[str, int] = {}
    for _, row in df.iterrows():
        name = str(row["AccSpeciesName"])
        accid = int(row["AccSpeciesID"])
        key = norm_spaces(name).lower()
        # keep first (good enough)
        if key not in name_to_id:
            name_to_id[key] = accid
    return name_to_id


def build_accid_to_pathway(try_traits_path: Path) -> Dict[int, PathwayResult]:
    df = pd.read_csv(try_traits_path)

    # Keep only photosynthesis rows
    trait_col = df["TraitName"].astype(str).map(norm_spaces)
    df = df[trait_col == "Photosynthesis pathway"].copy()

    # For each AccSpeciesID:
    # - clean = first OrigValueStr exactly 'C3' or 'C4'
    # - raw   = first OrigValueStr encountered (whatever it is)
    accid_to_raw: Dict[int, str] = {}
    accid_to_clean: Dict[int, str] = {}

    for _, row in df.iterrows():
        try:
            accid = int(row["AccSpeciesID"])
        except Exception:
            continue

        raw = norm_spaces(str(row.get("OrigValueStr", "")))

        if accid not in accid_to_raw and raw != "":
            accid_to_raw[accid] = raw

        if accid not in accid_to_clean and raw in ("C3", "C4"):
            accid_to_clean[accid] = raw

    out: Dict[int, PathwayResult] = {}
    all_ids = set(accid_to_raw.keys()) | set(accid_to_clean.keys())
    for accid in all_ids:
        out[accid] = PathwayResult(
            clean=accid_to_clean.get(accid),
            raw=accid_to_raw.get(accid),
        )
    return out


# ----------------------------
# Lookup helper (used by audit + site processing)
# ----------------------------
def resolve_accid_and_raw_pathway(
    raw_token: str,
    name_to_accid: Dict[str, int],
    accid_to_path: Dict[int, PathwayResult],
) -> Tuple[Optional[int], Optional[str]]:
    """
    raw_token: exact token from CSV (trimmed)
    Returns:
      (AccSpeciesID or None, raw OrigValueStr or None)
    """
    normalized = normalize_species_token(raw_token)
    if not normalized:
        return None, None

    key = norm_spaces(normalized).lower()
    accid = name_to_accid.get(key)
    if accid is None:
        return None, None

    pr = accid_to_path.get(accid)
    raw_path = pr.raw if pr else None
    return accid, raw_path


# ----------------------------
# Main processing
# ----------------------------
def classify_site_pathway(species_to_pathway: Dict[str, Optional[str]]) -> str:
    """
    Uses unique taxa only.
    Dominance is computed over taxa with known pathway (C3/C4).
    - If no known taxa -> Unknown
    - Else if max(C3,C4)/total >= threshold -> dominant (C3 or C4)
    - Else -> Mixed
    """
    known = [v for v in species_to_pathway.values() if v in ("C3", "C4")]
    if not known:
        return "Unknown"

    c3 = sum(1 for v in known if v == "C3")
    c4 = sum(1 for v in known if v == "C4")
    total = c3 + c4  # > 0

    frac_c3 = c3 / total
    frac_c4 = c4 / total

    if frac_c3 >= DOMINANCE_THRESHOLD:
        return "C3"
    if frac_c4 >= DOMINANCE_THRESHOLD:
        return "C4"
    return "Mixed"


def write_lookup_audit(
    sites_df: pd.DataFrame,
    name_to_accid: Dict[str, int],
    accid_to_path: Dict[int, PathwayResult],
    out_path: Path,
) -> None:
    """
    outputs/species/lookup_audit.csv

    Columns:
      - species: exact token from manually_filtered.csv (split on commas, trimmed)
      - AccSpeciesID: blank if not found
      - photo_pathway: raw OrigValueStr (whatever it is), blank if not found
    """
    ensure_parent(out_path)

    if "dominant_species" not in sites_df.columns:
        raise ValueError("Sites DF missing dominant_species column (needed for lookup_audit).")

    raw_tokens: Set[str] = set()
    for v in sites_df["dominant_species"].tolist():
        if pd.isna(v):
            continue
        for tok in split_species_list_raw_tokens(str(v)):
            raw_tokens.add(tok)

    # Deterministic ordering, case-insensitive
    ordered = sorted(raw_tokens, key=lambda x: x.lower())

    rows: List[Dict[str, str]] = []
    for tok in ordered:
        accid, raw_path = resolve_accid_and_raw_pathway(tok, name_to_accid, accid_to_path)
        rows.append(
            {
                "species": tok,
                "AccSpeciesID": str(accid) if accid is not None else "",
                "photo_pathway": str(raw_path) if raw_path is not None else "",
            }
        )

    pd.DataFrame(rows, columns=["species", "AccSpeciesID", "photo_pathway"]).to_csv(out_path, index=False)


def main() -> None:
    ensure_parent(OUT_SITES)
    ensure_parent(OUT_UNMATCHED)
    ensure_parent(OUT_UNKNOWN_PATHWAY)
    ensure_parent(OUT_LOOKUP_AUDIT)

    # 1) Build lookup dictionaries once
    name_to_accid = build_name_to_accid(TRY_ACC)
    accid_to_path = build_accid_to_pathway(TRY_TRAITS)

    # 2) Load sites
    sites = pd.read_csv(SITES_CSV)

    # Required columns
    required = {"sitename", "lat", "lon", "koeppen_geiger", "dominant_species", "meta_json"}
    missing = required - set(sites.columns)
    if missing:
        raise ValueError(f"Sites CSV missing columns: {sorted(missing)}")

    # NEW: write lookup audit (based on the raw dominant_species tokens in manually_filtered.csv)
    write_lookup_audit(sites, name_to_accid, accid_to_path, OUT_LOOKUP_AUDIT)

    unmatched_species: Set[str] = set()

    # For diagnostics: species strings that matched AccID but didn't get clean pathway
    # We store: species_string, accid, raw_origvalues (set), reason
    unknown_pathway_info: Dict[Tuple[str, int], Dict[str, object]] = {}

    out_rows: List[Dict[str, object]] = []

    for _, row in sites.iterrows():
        sitename = str(row["sitename"])
        lat = float(row["lat"])
        lon = float(row["lon"])
        kg = str(row["koeppen_geiger"]).strip()
        dominant_species = str(row["dominant_species"]).strip()
        meta_json = str(row["meta_json"]).strip()

        species_list = split_species_list(dominant_species)
        # unique taxa only (per rule)
        unique_species = sorted(set(species_list), key=lambda x: x.lower())

        # Map species -> AccID (or unmatched)
        species_to_accid: Dict[str, int] = {}
        for sp in unique_species:
            key = norm_spaces(sp).lower()
            accid = name_to_accid.get(key)
            if accid is None:
                unmatched_species.add(sp)
                continue
            species_to_accid[sp] = accid

        # Map species -> clean pathway ('C3'/'C4'/None)
        species_to_clean: Dict[str, Optional[str]] = {}
        for sp, accid in species_to_accid.items():
            pr = accid_to_path.get(accid)
            clean = pr.clean if pr else None
            species_to_clean[sp] = clean

            # diagnostics: matched accid but no clean pathway
            if clean not in ("C3", "C4"):
                raw = pr.raw if pr else None
                k = (sp, accid)
                if k not in unknown_pathway_info:
                    unknown_pathway_info[k] = {
                        "species_string": sp,
                        "AccSpeciesID": accid,
                        "raw_OrigValueStr_values": set(),
                        "reason": "no_clean_C3_C4",
                    }
                if raw:
                    unknown_pathway_info[k]["raw_OrigValueStr_values"].add(raw)

        # Site pathway label (dominance uses ONLY clean C3/C4)
        site_pathway = classify_site_pathway(species_to_clean)

        # Primary veg type derived from union species list
        primary_veg_type = infer_primary_veg_type(unique_species)

        out_rows.append(
            {
                "sitename": sitename,
                "lat": lat,
                "lon": lon,
                "koeppen_geiger": kg,
                "photo_pathway": site_pathway,
                "dominant_species": ", ".join(unique_species) if unique_species else "unknown",
                "primary_veg_type": primary_veg_type,
                "meta_json": meta_json,
            }
        )

    # 3) Write outputs
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_SITES, index=False)

    # unmatched_species.csv
    pd.DataFrame({"species_string": sorted(unmatched_species, key=lambda x: x.lower())}).to_csv(OUT_UNMATCHED, index=False)

    # unknown_pathway_species.csv
    diag_rows = []
    for (sp, accid), info in unknown_pathway_info.items():
        raw_vals = sorted(list(info["raw_OrigValueStr_values"]))
        diag_rows.append(
            {
                "species_string": info["species_string"],
                "AccSpeciesID": info["AccSpeciesID"],
                "raw_OrigValueStr_values": "; ".join(raw_vals) if raw_vals else "",
                "reason": info["reason"],
            }
        )
    diag_df = pd.DataFrame(diag_rows).sort_values(["species_string", "AccSpeciesID"])
    diag_df.to_csv(OUT_UNKNOWN_PATHWAY, index=False)

    # 4) Print small terminal diagnostics
    total_sites = len(out_df)
    n_unknown_sites = int((out_df["photo_pathway"] == "Unknown").sum())
    n_mixed_sites = int((out_df["photo_pathway"] == "Mixed").sum())
    n_c3_sites = int((out_df["photo_pathway"] == "C3").sum())
    n_c4_sites = int((out_df["photo_pathway"] == "C4").sum())

    print("\n=== Site pathway summary ===")
    print(f"Total sites: {total_sites}")
    print(f"C3: {n_c3_sites} | C4: {n_c4_sites} | Mixed: {n_mixed_sites} | Unknown: {n_unknown_sites}")
    print(f"Wrote: {OUT_SITES}")

    print("\n=== Species lookup diagnostics ===")
    print(f"Unmatched species strings (no AccSpeciesID): {len(unmatched_species)}")
    print(f"Wrote: {OUT_UNMATCHED}")

    # Count unique species strings that matched ID but had no clean pathway
    unknown_species_strings = {r["species_string"] for r in diag_rows}
    print(f"Matched ID but no clean C3/C4 pathway: {len(unknown_species_strings)} species strings")
    print(f"Total (species,AccID) pairs in this category: {len(diag_rows)}")
    print(f"Wrote: {OUT_UNKNOWN_PATHWAY}")

    print("\n=== Lookup audit ===")
    print(f"Wrote: {OUT_LOOKUP_AUDIT}")

    # show top 25 most common raw values (helps see what's going on)
    raw_counter = defaultdict(int)
    for r in diag_rows:
        raw = (r.get("raw_OrigValueStr_values") or "").strip()
        if raw:
            raw_counter[raw] += 1

    if raw_counter:
        print("\nTop raw OrigValueStr values among non-clean pathways:")
        for raw, ct in sorted(raw_counter.items(), key=lambda x: x[1], reverse=True)[:25]:
            print(f"  {raw}: {ct}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
