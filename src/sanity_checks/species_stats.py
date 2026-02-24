import pandas as pd

# Absolute path
csv_path = "/Users/ellenhuang/Library/CloudStorage/OneDrive-TheUniversityofWesternOntario/year3.5/USRI2025/phenocam_project/outputs/sites/polygon_filtered.csv"

# Read file
df = pd.read_csv(csv_path)

# Collect unique species
unique_species = set()

for species_list in df["dominant_species"].dropna():
    species = [s.strip() for s in species_list.split(",")]
    unique_species.update(species)

print(f"Total unique dominant species: {len(unique_species)}")
