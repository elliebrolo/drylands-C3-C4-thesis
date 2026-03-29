#!/usr/bin/env python3
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

# ----------------------------
# Configuration
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # adjust if needed

SITES_CSV = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
LOOKUP_AUDIT = PROJECT_ROOT / "outputs" / "species" / "lookup_audit.csv"

OUT_SITES = PROJECT_ROOT / "outputs" / "sites" / "100dom_photosynthesis_labels.csv"
OUT_SITE_LABEL_COUNTS = PROJECT_ROOT / "outputs" / "stats" / "100dom_site_label_counts.csv"


DOMINANCE_THRESHOLD = 1
  # 0.67 & 0.75 have the same results => dominant, else Mixed

# Optional: Manual fallbacks applied at token-level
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
    Minimal normalization: trim, collapse spaces, remove trailing punct, apply FALLBACK_MAP,
    case-insensitive matching for lookup.
    """
    t = norm_spaces(strip_trailing_punct(str(token)))
    if not t:
        return ""

    # drop tokens that are literally just an author abbrev like "L."
    if re.fullmatch(r"[A-Za-z]\.", t):
        return ""

    low = t.lower()
    if low in FALLBACK_MAP:
        t = FALLBACK_MAP[low]
        t = norm_spaces(strip_trailing_punct(t))

    return t


def split_species_list(dominant_species: str) -> List[str]:
    # per your rule: separated ONLY by commas
    parts = [normalize_species_token(p) for p in str(dominant_species).split(",")]
    return [p for p in parts if p]


def infer_primary_veg_type(species: Iterable[str]) -> str:
    """
    Simple deterministic heuristic based on union species list.
    """
    s = " ".join(sp.lower() for sp in species)

    # wetland cues
    if any(x in s for x in ["typha", "schoenoplectus", "bolboschoenus"]):
        return "WL"

    # woody cues
    woody_genera = [
        "quercus", "pinus", "picea", "abies", "juniperus", "larix", "populus",
        "calocedrus", "arctostaphylos", "ostr ya", "fraxinus"
    ]
    if any(g in s for g in woody_genera):
        if any(g in s for g in ["pinus", "picea", "abies", "juniperus", "larix", "calocedrus"]):
            return "EN"
        if "quercus" in s or "populus" in s:
            return "DB"
        return "DB"

    # agriculture cues
    crops = ["zea", "triticum", "glycine", "oryza", "medicago", "brassica", "pisum", "cicer", "helianthus", "olea"]
    if any(c in s for c in crops):
        return "AG"

    # shrub cues
    shrub_genera = ["artemisia", "larrea", "prosopis", "ephedra", "krascheninnikovia", "tamarix", "yucca"]
    if any(g in s for g in shrub_genera):
        return "SH"

    return "GR"


def classify_site_pathway(species_to_pathway: Dict[str, Optional[str]]) -> str:
    """
    Dominance computed over unique taxa with pathway exactly in {C3, C4}.
    CAM and blanks are ignored for dominance.
    If no C3/C4 taxa exist => 'Unknown' (you can change to 'Mixed' if you truly want only 3 labels).
    """
    known = [v for v in species_to_pathway.values() if v in ("C3", "C4")]
    if not known:
        return "Unknown"

    c3 = sum(1 for v in known if v == "C3")
    c4 = sum(1 for v in known if v == "C4")
    total = c3 + c4

    if total == 0:
        return "Unknown"

    if (c3 / total) >= DOMINANCE_THRESHOLD:
        return "C3"
    if (c4 / total) >= DOMINANCE_THRESHOLD:
        return "C4"
    return "Mixed"


def build_species_to_pathway(lookup_audit_path: Path) -> Dict[str, Optional[str]]:
    """
    Build dict: normalized_species_name(lowercase) -> pathway (string or None).
    If duplicates exist, prefer exact C3/C4 over others; otherwise keep first non-empty.
    """
    df = pd.read_csv(lookup_audit_path)

    # expected columns: species, AccSpeciesID, photo_pathway
    required = {"species", "photo_pathway"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"lookup_audit.csv missing columns: {sorted(missing)}")

    out: Dict[str, Optional[str]] = {}

    def pathway_rank(p: str) -> int:
        # higher is better
        if p in ("C3", "C4"):
            return 3
        if p == "CAM":
            return 2
        if p.strip() != "":
            return 1
        return 0

    for _, row in df.iterrows():
        name = normalize_species_token(row["species"])
        if not name:
            continue
        key = norm_spaces(name).lower()

        raw = "" if pd.isna(row.get("photo_pathway")) else str(row.get("photo_pathway"))
        p = norm_spaces(raw)
        p = p if p != "" else None

        if key not in out:
            out[key] = p
        else:
            cur = out[key] or ""
            new = p or ""
            if pathway_rank(new) > pathway_rank(cur):
                out[key] = p

    return out

def write_site_label_counts(out_df: pd.DataFrame, out_path: Path) -> None:
    """
    Writes a simple distribution table of site labels.
    Columns: label,count
    """
    ensure_parent(out_path)
    vc = out_df["photo_pathway"].value_counts(dropna=False)

    # Ensure stable ordering (and include Unknown if present)
    ordered_labels = ["C3", "C4", "Mixed", "Unknown"]
    rows = []
    for lab in ordered_labels:
        if lab in vc.index:
            rows.append({"label": lab, "count": int(vc[lab])})

    # Include any other unexpected labels (just in case)
    extras = [x for x in vc.index.tolist() if x not in ordered_labels]
    for lab in sorted(extras, key=str):
        rows.append({"label": str(lab), "count": int(vc[lab])})

    pd.DataFrame(rows).to_csv(out_path, index=False)

# ----------------------------
# Main
# ----------------------------
def main() -> None:
    ensure_parent(OUT_SITES)

    # Load lookup_audit => species -> pathway
    species_lookup = build_species_to_pathway(LOOKUP_AUDIT)

    # Load sites
    sites = pd.read_csv(SITES_CSV)
    required = {"sitename", "lat", "lon", "dominant_species", "koeppen_geiger", "meta_json"}
    missing = required - set(sites.columns)
    if missing:
        raise ValueError(f"Sites CSV missing columns: {sorted(missing)}")

    out_rows: List[Dict[str, object]] = []

    # diagnostics
    species_not_in_audit: Set[str] = set()
    per_site_counts: List[Tuple[str, int, int, int, int]] = []  # sitename, n_taxa, n_c3, n_c4, n_other

    for _, row in sites.iterrows():
        sitename = str(row["sitename"])
        lat = float(row["lat"])
        lon = float(row["lon"])
        kg = str(row["koeppen_geiger"]).strip()
        meta_json = str(row["meta_json"]).strip()

        # Build union list (unique taxa only)
        tokens = split_species_list(row["dominant_species"])
        unique_species = sorted(set(tokens), key=lambda x: x.lower())

        # map taxa -> pathway (from lookup_audit)
        species_to_path: Dict[str, Optional[str]] = {}
        for sp in unique_species:
            key = norm_spaces(sp).lower()
            p = species_lookup.get(key)  # may be None
            if p is None:
                species_not_in_audit.add(sp)
            species_to_path[sp] = p

        # classify site
        site_label = classify_site_pathway(species_to_path)

        # primary veg type: prefer existing column if present and non-empty, else infer
        pvt = ""
        if "primary_veg_type" in sites.columns:
            pvt = "" if pd.isna(row.get("primary_veg_type")) else str(row.get("primary_veg_type")).strip()
        if not pvt:
            pvt = infer_primary_veg_type(unique_species)

        # diagnostics counts
        n_c3 = sum(1 for v in species_to_path.values() if v == "C3")
        n_c4 = sum(1 for v in species_to_path.values() if v == "C4")
        n_other = sum(1 for v in species_to_path.values() if (v not in (None, "", "C3", "C4")))
        per_site_counts.append((sitename, len(unique_species), n_c3, n_c4, n_other))

        out_rows.append(
            {
                "sitename": sitename,
                "lat": lat,
                "lon": lon,
                "koeppen_geiger": kg,
                "photo_pathway": site_label,
                "dominant_species": ", ".join(unique_species) if unique_species else "",
                "primary_veg_type": pvt,
                "meta_json": meta_json,
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_df = out_df[
        ["sitename", "lat", "lon", "koeppen_geiger", "photo_pathway", "dominant_species", "primary_veg_type", "meta_json"]
    ]
    out_df.to_csv(OUT_SITES, index=False)

    write_site_label_counts(out_df, OUT_SITE_LABEL_COUNTS)
    print(f"Wrote: {OUT_SITE_LABEL_COUNTS}")

    # terminal diagnostics
    counts = out_df["photo_pathway"].value_counts(dropna=False).to_dict()

    print("\n=== Photosynthesis site labeling (from lookup_audit.csv) ===")
    print(f"Input sites: {len(out_df)}")
    print("Label counts:", counts)
    print(f"Wrote: {OUT_SITES}")

    if species_not_in_audit:
        print("\nWARNING: species present in sites but missing from lookup_audit.csv:")
        for sp in sorted(species_not_in_audit, key=lambda x: x.lower()):
            print(f"  - {sp}")

    # optional: show sites with 0 C3/C4 (these become Unknown)
    zero_known = [s for (s, n_taxa, n_c3, n_c4, n_other) in per_site_counts if (n_c3 + n_c4) == 0]
    if zero_known:
        print("\nSites with 0 taxa labeled C3/C4 (=> Unknown):")
        for s in zero_known:
            print(f"  - {s}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
