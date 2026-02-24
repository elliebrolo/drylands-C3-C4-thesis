import os
import json
import re

ORG_DIR = "./organized_data"
LOOKUP_JSON = "./output/cleaned_species_lookup.json"
SKIPPED_LOG = "./output/skipped_species_log.txt"
SITES_LIST = "./output/sites_of_interest.txt"
NET_SITES_JSON = "./output/net_sites_labeled.json"

def classify_and_add_photosynthesis():
    # Ensure output folder exists
    os.makedirs("./output", exist_ok=True)

    # Load lookup table of species -> Photosynthetic_Type
    with open(LOOKUP_JSON, "r", encoding="utf-8") as f:
        lookup = json.load(f)

    species_to_type = {
        entry["name"].lower(): entry.get("Photosynthetic_Type", "").upper()
        for entry in lookup
    }

    # Load sites of interest (folder names)
    with open(SITES_LIST, "r", encoding="utf-8") as f:
        sites_of_interest = [line.strip() for line in f if line.strip()]

    skipped_species = {}
    skipped_sites = {}
    updated_count = 0

    def classify_species(species_string: str) -> str:
        # Split by commas/semicolons/slashes and the words "and"/"or"
        species_list = [s.strip().lower() for s in re.split(r"[;,/]|\band\b|\bor\b", species_string, flags=re.IGNORECASE)]
        c3 = c4 = total = 0

        for species in species_list:
            if not species:
                continue
            type_ = species_to_type.get(species, "")
            if type_ in ("C3", "C3/CAM"):
                c3 += 1
                total += 1
            elif type_ == "C4":
                c4 += 1
                total += 1
            else:
                skipped_species[species] = skipped_species.get(species, 0) + 1

        if total == 0:
            return "Unknown"
        if total >= 3:
            if c3 / total >= 0.7:
                return "C3-dominant"
            if c4 / total >= 0.7:
                return "C4-dominant"
            return "Mixed"
        return "C3-dominant" if c3 > c4 else "C4-dominant"

    # Walk sites and update meta
    for site in os.listdir(ORG_DIR):
        if site not in sites_of_interest:
            continue

        site_dir = os.path.join(ORG_DIR, site, "metadata")
        if not os.path.isdir(site_dir):
            skipped_sites[site] = "Missing metadata directory"
            continue

        meta_updated = False
        had_json = False

        for file in os.listdir(site_dir):
            if not file.endswith("_meta.json"):
                continue
            had_json = True
            file_path = os.path.join(site_dir, file)

            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            dom_species = data.get("phenocam_site", {}).get("dominant_species", "")
            if not dom_species:
                skipped_sites[site] = "No dominant_species field"
                continue

            plant_type = classify_species(dom_species)
            data.setdefault("phenocam_site", {})["Photosynthetic_Type"] = plant_type

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            updated_count += 1
            meta_updated = True

        if not meta_updated and not had_json:
            skipped_sites[site] = "No metadata JSON file"

    print(f"✅ Updated {updated_count} site meta files with photosynthetic type.")

    # Log skipped species
    if skipped_species:
        with open(SKIPPED_LOG, "w", encoding="utf-8") as f:
            for species, count in sorted(skipped_species.items(), key=lambda x: -x[1]):
                f.write(f"{species} — skipped in {count} site(s)\n")
        print(f"⚠️ Skipped {len(skipped_species)} unmapped species. Logged to {SKIPPED_LOG}")
    else:
        print("✅ No skipped species. All dominant species had mapped types.")

    # Log skipped sites
    if skipped_sites:
        site_debug_log = "./output/skipped_sites_debug.txt"
        with open(site_debug_log, "w", encoding="utf-8") as f:
            for site, reason in sorted(skipped_sites.items()):
                f.write(f"{site}: {reason}\n")
        print(f"⚠️ Skipped {len(skipped_sites)} sites. See details in {site_debug_log}")
    else:
        print("✅ All target sites updated successfully.")

    # NEW: write net labeled sites = sites_of_interest - skipped_sites.keys()
    net_sites = sorted(set(sites_of_interest) - set(skipped_sites.keys()))
    with open(NET_SITES_JSON, "w", encoding="utf-8") as f:
        json.dump(net_sites, f, indent=2, ensure_ascii=False)
    print(f"🗂️ Net labeled sites written to {NET_SITES_JSON} (count: {len(net_sites)})")

if __name__ == "__main__":
    classify_and_add_photosynthesis()
