import os
import pandas as pd
import json
import re
from species.normalizer import normalize_species_name


def map_species_to_id(csv_file, species_json_path, output_json_path):
    if os.path.exists(output_json_path) and os.path.getsize(output_json_path) > 0:
        print(f"✅ Skipping ID mapping: {output_json_path} already populated.")
        return

    df = pd.read_csv(csv_file, low_memory=False)
    df["AccSpeciesName"] = df["AccSpeciesName"].str.strip().str.lower()

    with open(species_json_path, "r") as f:
        species_data = json.load(f)

    name_to_id = dict(zip(df["AccSpeciesName"], df["AccSpeciesID"]))

    # Build genus fallback map
    genus_to_species = {}
    for name, sid in name_to_id.items():
        genus = name.split()[0]
        if genus not in genus_to_species:
            genus_to_species[genus] = []
        genus_to_species[genus].append((name, sid))

    matched_ids = []
    unmatched_species = []

    for species in species_data:
        original_name = species["name"]
        normalized_name = normalize_species_name(original_name)

        if normalized_name in name_to_id:
            species["AccSpeciesID"] = name_to_id[normalized_name]
            species["matched_using"] = "exact"
            matched_ids.append(name_to_id[normalized_name])
            continue

        # Try genus match if species-level match fails
        genus = normalized_name.split()[0]
        genus_sp_key = f"{genus} sp"

        if genus_sp_key in name_to_id:
            species["AccSpeciesID"] = name_to_id[genus_sp_key]
            species["matched_using"] = "genus sp fallback"
            matched_ids.append(name_to_id[genus_sp_key])
            continue

        # Fallback to first matching species in genus
        if genus in genus_to_species and genus_to_species[genus]:
            fallback_id = genus_to_species[genus][0][1]  # first match
            species["AccSpeciesID"] = fallback_id
            species["matched_using"] = "genus first species fallback"
            matched_ids.append(fallback_id)
            continue

        unmatched_species.append(original_name)

    with open(output_json_path, "w") as f:
        json.dump(species_data, f, indent=2)

    print(f"✅ Mapped {len(matched_ids)} species to AccSpeciesID")
    print(f"❌ Unmatched species: {len(unmatched_species)}")
    if unmatched_species:
        print(f"🔍 Examples: {unmatched_species[:5]}")
