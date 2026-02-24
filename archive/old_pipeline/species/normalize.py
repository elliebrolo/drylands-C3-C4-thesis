# species/normalize.py

import re

def normalize_species_name(name):
    name = name.lower().strip()

    replacements = {
        # Spelling differences
        "sp.": "sp",
        "spp.": "sp",
        "ssp.": "subsp.",
        "rytidosperma caespitosa": "rytidosperma caespitosum",
        "allenrolfia occidentalis": "allenrolfea occidentalis",
        "artemesia tridentata var wyomingensis": "artemisia tridentata subsp. wyomingensis",
        "artemisia tridentata ssp. vaseyana": "artemisia tridentata subsp. vaseyana",
        "artemesia tridentata ssp. wyomingensis": "artemisia tridentata subsp. wyomingensis",
        "larrea tridentada": "larrea tridentata",
        "populus fremonti": "populus fremontii",
        "sporobolus r.": "sporobolus recurvatus",
        "sporobolus flexosus": "sporobolus flexuosus",
        "formosa koa": "acacia confusa",
        "alhagi ssp.": "alhagi sp",
        "pleuraphis mutica": "hilaria mutica",

        # Generalizing to genus level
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

    for pattern, replacement in replacements.items():
        name = name.replace(pattern, replacement)

    name = re.sub(r"\s+", " ", name)  # Normalize extra spaces
    return name