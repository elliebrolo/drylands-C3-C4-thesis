"""
Color-coded ALL_SITES_overlay.png by photosynthetic pathway (photo_pathway).

Reads:
- outputs/sites/site_climate_model_table.csv  (contains sitename + 12 monthly t2m climatology cols)
- /Users/ellenhuang/Library/CloudStorage/OneDrive-TheUniversityofWesternOntario/year3.5/USRI2025/phenocam_project/data/processed/metadata.csv
  (contains sitename, photo_pathway)

Writes:
- outputs/figures/site_monthly_temp/ALL_SITES_overlay_by_pathway.png
- (optional) per-site plots remain the same if you keep them enabled
"""
from __future__ import annotations

from pathlib import Path
from io import StringIO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional smoothing (sinusoidal-looking curve) via cubic spline
try:
    from scipy.interpolate import make_interp_spline
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


IN_CSV = Path("outputs/sites/100dom_site_climate_model_table.csv")
METADATA_CSV = Path("data/processed/100dom_metadata.csv")

OUT_DIR = Path("outputs/figures/site_monthly_temp")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MONTH_COLS = [f"t2m_clim_m{m:02d}_c" for m in range(1, 13)]
MONTHS = np.arange(1, 13)

# Fixed colors by dominance/pathway label
PATHWAY_COLORS = {
    "C3": "#BDBDBD",   # light grey (background)
    "C4": "#FF6701",   # strong orange E66100
    "Mixed": "#A589AC",         # deep purple 5E3C99
}


def smooth_curve(x: np.ndarray, y: np.ndarray, n: int = 300):
    if not HAS_SCIPY:
        return x, y
    x_new = np.linspace(x.min(), x.max(), n)
    spline = make_interp_spline(x, y, k=3)
    return x_new, spline(x_new)


def safe_filename(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def read_csv_after_header(path: Path, header_prefix: str = "sitename,") -> pd.DataFrame:
    """
    Your file may have prose lines at the top that are NOT comments.
    This skips everything until we hit the real CSV header line.
    """
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith(header_prefix):
            header_idx = i
            break

    if header_idx is None:
        raise ValueError(f"Could not find a header line starting with '{header_prefix}' in {path}")

    data = "".join(lines[header_idx:])
    return pd.read_csv(StringIO(data))


def load_site_to_pathway(metadata_csv: Path) -> dict[str, str]:
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_csv}")

    md = pd.read_csv(metadata_csv, usecols=["sitename", "photo_pathway"])
    md["sitename"] = md["sitename"].astype(str).str.strip()

    # Normalize pathway strings a bit (keeps your canonical labels if already clean)
    md["photo_pathway"] = md["photo_pathway"].astype(str).str.strip()
    md.loc[md["photo_pathway"].isin(["nan", "NaN", "None", ""]), "photo_pathway"] = "unknown"

    return dict(zip(md["sitename"], md["photo_pathway"]))


def plot_overlay_by_pathway(
    df: pd.DataFrame,
    site_to_pathway: dict[str, str],
    out_png: Path,
    max_sites: int | None = 200,
    alpha: float = 0.25,
) -> None:
    """
    Overlay plot where each site's curve color is determined by photo_pathway.
    """
    df_use = df.copy()
    if max_sites is not None:
        df_use = df_use.head(max_sites)

    # track counts for legend labels
    counts = {k: 0 for k in PATHWAY_COLORS.keys()}

    fig, ax = plt.subplots(figsize=(10, 6))

    for _, r in df_use.iterrows():
        sitename = str(r["sitename"]).strip()
        y = r[MONTH_COLS].to_numpy(dtype=float)

        if np.any(np.isnan(y)):
            continue

        pathway = site_to_pathway.get(sitename, "unknown")
        if pathway not in PATHWAY_COLORS:
            pathway = "unknown"

        counts[pathway] += 1
        color = PATHWAY_COLORS[pathway]

        x_s, y_s = smooth_curve(MONTHS, y)
        ax.plot(x_s, y_s, alpha=alpha, color=color)

    ax.set_title("Monthly 2 m Air Temperature Climatology (30-year mean)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(MONTHS)
    ax.set_xlim(1, 12)
    ax.grid(False)

    # Legend (only show categories that actually appeared)
    handles = []
    labels = []
    for k, c in PATHWAY_COLORS.items():
        if counts.get(k, 0) > 0:
            handles.append(plt.Line2D([0], [0], color=c, lw=2))
            labels.append(f"{k} (n={counts[k]})")
    ax.legend(handles, labels, frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    site_to_pathway = load_site_to_pathway(METADATA_CSV)

    df = read_csv_after_header(IN_CSV, header_prefix="sitename,")

    needed = {"sitename", *MONTH_COLS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{IN_CSV} missing columns: {sorted(missing)}")

    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    for c in MONTH_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Overlay (colored)
    overlay_png = OUT_DIR / "ALL_SITES_overlay_by_pathway.png"
    plot_overlay_by_pathway(df, site_to_pathway, overlay_png, max_sites=300, alpha=0.25)

    if HAS_SCIPY:
        print("[OK] Used spline smoothing (scipy) for sinusoidal-style curves.")
    else:
        print("[WARN] scipy not installed; month-to-month straight lines only.")
        print("       Enable smoothing: pip install scipy")

    print(f"[OK] Wrote overlay plot: {overlay_png}")


if __name__ == "__main__":
    main()
