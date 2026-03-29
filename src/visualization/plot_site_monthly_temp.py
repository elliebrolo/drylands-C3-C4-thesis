"""Reads:
- outputs/sites/site_climate_model_table.csv  (contains sitename + 12 monthly t2m climatology cols)
- /data/processed/metadata.csv
  (contains sitename, photo_pathway)

Writes:
- outputs/figures/site_monthly_temp/ALL_SITES_overlay.png
- Wrote 99 per-site plots to: outputs/figures/site_monthly_temp
"""


from __future__ import annotations

from pathlib import Path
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
    Your file has prose lines at the top that are NOT comments.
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
        raise ValueError(
            f"Could not find a header line starting with '{header_prefix}' in {path}"
        )

    from io import StringIO
    data = "".join(lines[header_idx:])
    return pd.read_csv(StringIO(data))


def load_site_to_pathway(metadata_csv: Path) -> dict[str, str]:
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_csv}")

    md = pd.read_csv(metadata_csv, usecols=["sitename", "photo_pathway"])
    md["sitename"] = md["sitename"].astype(str).str.strip()
    md["photo_pathway"] = md["photo_pathway"].astype(str).str.strip()
    return dict(zip(md["sitename"], md["photo_pathway"]))


def plot_one_site(sitename: str, pathway: str, y: np.ndarray, out_png: Path) -> None:
    x_s, y_s = smooth_curve(MONTHS, y)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(x_s, y_s)
    ax.scatter(MONTHS, y, s=18)

    ax.set_title(
        "Monthly 2m temperature climatology (30-year mean)\n"
        f"{sitename}  |  photo_pathway: {pathway}"
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(MONTHS)
    ax.set_xlim(1, 12)
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_overlay(df: pd.DataFrame, out_png: Path, max_sites: int = 60) -> None:
    df_use = df.head(max_sites).copy()

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for _, r in df_use.iterrows():
        y = r[MONTH_COLS].to_numpy(dtype=float)
        if np.any(np.isnan(y)):
            continue
        x_s, y_s = smooth_curve(MONTHS, y)
        ax.plot(x_s, y_s, alpha=0.25)

    ax.set_title(f"Monthly temperature overlay (up to {max_sites} sites)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(MONTHS)
    ax.set_xlim(1, 12)
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    # Load mapping: sitename -> photo_pathway
    site_to_pathway = load_site_to_pathway(METADATA_CSV)

    # Robust read (skips non-comment prose at top)
    df = read_csv_after_header(IN_CSV, header_prefix="sitename,")

    needed = {"sitename", *MONTH_COLS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{IN_CSV} missing columns: {sorted(missing)}")

    # Ensure numeric
    df = df.copy()
    df["sitename"] = df["sitename"].astype(str).str.strip()
    for c in MONTH_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Per-site plots
    n_written = 0
    for _, r in df.iterrows():
        sitename = str(r["sitename"]).strip()
        y = r[MONTH_COLS].to_numpy(dtype=float)

        if np.any(np.isnan(y)):
            continue

        pathway = site_to_pathway.get(sitename, "unknown")

        out_png = OUT_DIR / f"{safe_filename(sitename)}_t2m_clim.png"
        plot_one_site(sitename, pathway, y, out_png)
        n_written += 1

    # Overlay plot
    overlay_png = OUT_DIR / "ALL_SITES_overlay.png"
    plot_overlay(df, overlay_png, max_sites=60)

    if HAS_SCIPY:
        print("[OK] Used spline smoothing (scipy) for sinusoidal-style curves.")
    else:
        print("[WARN] scipy not installed; month-to-month straight lines only.")
        print("       Enable smoothing: pip install scipy")

    print(f"[OK] Wrote {n_written} per-site plots to: {OUT_DIR}")
    print(f"[OK] Wrote overlay plot: {overlay_png}")


if __name__ == "__main__":
    main()
