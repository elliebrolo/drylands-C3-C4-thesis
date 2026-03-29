from pathlib import Path
import pandas as pd

INPUT_CSV = Path("data/processed/100dom_metadata.csv")


def main():
    df = pd.read_csv(INPUT_CSV)

    counts = (
        df["koeppen_geiger"]
        .fillna("Unknown")
        .value_counts(dropna=False)
        .sort_index()
    )

    print("Number of sites per koeppen_geiger value:\n")
    for kg_class, count in counts.items():
        print(f"{kg_class}: {count}")


if __name__ == "__main__":
    main()