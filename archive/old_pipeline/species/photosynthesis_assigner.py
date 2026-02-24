import pandas as pd
import json
import os

'''
File Path: 
    phenocam_project/species/photosynthesis_assigner.py
Purpose:
    - Maps species information
Inputs:
    TryAccSpecies.csv       // Large species data table from TRY Plant Trait Database
    
'''

TRY_CSV = "./species/speciesTRYData.csv"
MAPPED_SPECIES_JSON = "./output/mapped_species_id.json"  # output of ID mapper
OUTPUT_JSON = "./output/cleaned_species_lookup.json"

def assign_photosynthetic_type(try_data_csv, species_list, output_json_path):
    # Load TRY data
    df = pd.read_csv(try_data_csv, dtype=str, low_memory=False)
    df = df[df["TraitName"] == "Photosynthesis pathway"]
    df = df[["AccSpeciesID", "OrigValueStr"]].dropna()

    id_to_photosynthesis = (
        df.groupby("AccSpeciesID")["OrigValueStr"]
        .first()
        .str.upper()
        .to_dict()
    )

    updated = 0
    for species in species_list:
        sid = str(species.get("AccSpeciesID"))
        current_type = species.get("Photosynthetic_Type", "").strip().upper()

        # Check if species is missing a known type and we have a match for its AccSpeciesID
        if sid and sid in id_to_photosynthesis and current_type not in {"C3", "C4", "C3/C4", "C3/CAM"}:
            species["Photosynthetic_Type"] = id_to_photosynthesis[sid]
            updated += 1
        else:
            print(f"Skipped {species.get('name')} — existing type: {current_type} or missing ID in TRY")



    # Save updated file
    with open(output_json_path, "w") as f:
        json.dump(species_list, f, indent=2)

    print(f"✅ Updated {updated} species with missing C3/C4 type")

if __name__ == "__main__":
    # Load existing species list
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r") as f:
            species_list = json.load(f)
    else:
        with open(MAPPED_SPECIES_JSON, "r") as f:
            species_list = json.load(f)

    # Assign/update missing photosynthetic types
    assign_photosynthetic_type(TRY_CSV, species_list, OUTPUT_JSON)