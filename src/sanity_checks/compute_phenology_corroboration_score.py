from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


IN_SITE_YEARLY = Path("outputs/phenology/site_yearly_metrics.csv")
OUT = Path("outputs/phenology/site_level_corroboration.csv")


def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def main():
    df = pd.read_csv(IN_SITE_YEARLY)

    required = {"sitename", "photo_pathway", "year", "n_peaks", "bimodality_source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {IN_SITE_YEARLY}: {sorted(missing)}")

    df["is_two_peaks"] = df["n_peaks"].fillna(0).astype(int) >= 2
    df["is_between_roi"] = df["bimodality_source"].fillna("none").eq("between_roi")
    df["is_within_roi"] = df["bimodality_source"].fillna("none").eq("within_roi")

    rows = []
    for sitename, g in df.groupby("sitename"):
        label = str(g["photo_pathway"].iloc[0])

        n_years = int(g["year"].nunique())
        if n_years == 0:
            continue

        pct_two_peaks = float(g["is_two_peaks"].mean())
        pct_between_roi = float(g["is_between_roi"].mean())
        pct_within_roi = float(g["is_within_roi"].mean())

        # Simple, interpretable "mixedness evidence" score
        # - two peaks indicates mixed phenology
        # - between-roi indicates spatial mixing
        mixed_evidence = 0.7 * pct_two_peaks + 0.3 * pct_between_roi

        if label.lower() == "mixed":
            score = mixed_evidence
        else:
            # for C3/C4: corroboration means "not behaving like mixed"
            score = 1.0 - mixed_evidence

        rows.append({
            "sitename": sitename,
            "photo_pathway": label,
            "n_years": n_years,
            "pct_years_two_peaks": round(pct_two_peaks, 3),
            "pct_years_between_roi_bimodality": round(pct_between_roi, 3),
            "pct_years_within_roi_bimodality": round(pct_within_roi, 3),
            "mixed_evidence_index": round(mixed_evidence, 3),
            "phenology_corroboration_score": round(clamp01(score), 3),
        })

    out = pd.DataFrame(rows).sort_values(["photo_pathway", "phenology_corroboration_score"], ascending=[True, False])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()