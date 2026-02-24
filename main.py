from sites.site_organizer import organize_site_data, extract_species_names
from species.id_mapper import map_species_to_id
from species.photosynthesis_assigner import assign_photosynthetic_type
from sites.update_meta import classify_and_add_photosynthesis  # <== NEW IMPORT

if __name__ == "__main__":
    print("--- Step 1: Organizing site data ---")
    organize_site_data()

    print("\n--- Step 2: Extracting species names ---")
    extract_species_names()

    print("\n--- Step 3: Matching species IDs ---")
    map_species_to_id(
        csv_file="./species/TryAccSpecies.csv",
        species_json_path="./output/raw_species.json",
        output_json_path="./output/mapped_species_id.json"
    )

    print("\n--- Step 4: Checking photosynthetic types ---")
    assign_photosynthetic_type(
        try_data_csv="./species/speciesTRYData.csv",
        species_json_path="./output/mapped_species_id.json",
        output_json_path="./output/cleaned_species_lookup.json"
    )

    print("\n--- Step 5: Writing C3/C4 label to each site ---")
    classify_and_add_photosynthesis()

    print("\n✅ All tasks complete!")
