# analysis/interactive_map.py
import os
import glob
import json
import numpy as np
import pandas as pd
import plotly.express as px

OUT_DIR = "./output"
ORG_DIR = "./organized_data"
METRICS_PATH = os.path.join(OUT_DIR, "site_metrics.csv")
OUT_HTML = os.path.join(OUT_DIR, "site_map.html")

# ---- helpers ---------------------------------------------------------------

def _load_coords_from_org(org_dir: str) -> dict:
    """
    Scan ./organized_data/<site>/metadata/*_meta.json for Latitude/Longitude.
    Returns {site: (lat, lon)} with floats where available.
    """
    coords = {}
    if not os.path.isdir(org_dir):
        return coords

    for site in sorted(os.listdir(org_dir)):
        sdir = os.path.join(org_dir, site)
        if not os.path.isdir(sdir):
            continue
        metas = glob.glob(os.path.join(sdir, "metadata", "*_meta.json"))
        lat = lon = None
        for mf in metas:
            try:
                with open(mf) as f:
                    data = json.load(f)
            except Exception:
                continue

            # look in both root and phenocam_site
            scopes = [data]
            if isinstance(data.get("phenocam_site"), dict):
                scopes.append(data["phenocam_site"])

            def _get(scope, *keys):
                for k in keys:
                    v = scope.get(k)
                    if isinstance(v, (int, float)):
                        return float(v)
                return None

            for scope in scopes:
                lat = lat or _get(scope, "Latitude", "lat", "LATITUDE")
                lon = lon or _get(scope, "Longitude", "lon", "LONGITUDE")
            if lat is not None and lon is not None:
                coords[site] = (lat, lon)
                break
    return coords


def _sqrt_size(map_mm: pd.Series, k: float = 0.08) -> pd.Series:
    """
    Convert MAP (mm) to marker area proxy via sqrt scaling.
    k controls overall marker size (tune to taste).
    """
    s = map_mm.clip(lower=0).astype(float)
    return k * np.sqrt(s)

# ---- main ------------------------------------------------------------------

def main():
    if not os.path.exists(METRICS_PATH):
        raise SystemExit(f"Missing {METRICS_PATH}. Run your phenology script first.")

    df = pd.read_csv(METRICS_PATH)

    # Backfill lat/lon from ORG if needed
    need_coords = not {"lat", "lon"}.issubset(df.columns)
    if need_coords:
        coord_map = _load_coords_from_org(ORG_DIR)
        if coord_map:
            df["lat"] = df["site"].map(lambda s: coord_map.get(s, (None, None))[0])
            df["lon"] = df["site"].map(lambda s: coord_map.get(s, (None, None))[1])

    # Keep rows with required fields
    required = ["site", "Photosynthetic_Type", "MAT", "MAP", "lat", "lon"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Cannot make map; missing columns: {missing_cols}. "
                         f"Add lat/lon to site_metrics.csv or ensure metadata has Latitude/Longitude.")

    d = df.dropna(subset=["MAT", "MAP", "lat", "lon"]).copy()
    if d.empty:
        raise SystemExit("After dropping rows without MAT/MAP/lat/lon, nothing remains to map.")

    # Normalize Photosynthetic_Type into 4 buckets
    def norm_group(x: str) -> str:
        s = (x or "").lower()
        if "mixed" in s: return "Mixed"
        if "c4" in s:    return "C4-dominant"
        if "c3" in s:    return "C3-dominant"
        return "Unknown"

    d["group"] = d["Photosynthetic_Type"].map(norm_group)

    # Marker symbol by group
    symbol_map = {
        "C3-dominant": "circle",
        "C4-dominant": "triangle-up",
        "Mixed": "diamond",
        "Unknown": "square",
    }

    # Size from MAP (sqrt), set a practical pixel cap for visibility
    d["size_px"] = _sqrt_size(d["MAP"], k=0.1)
    size_max = float(np.percentile(d["size_px"], 95) if len(d) > 10 else d["size_px"].max())
    size_max = max(size_max, 6.0)  # ensure visible

    # Build interactive scatter_geo (no Mapbox token needed)
    hover_cols = {
        "site": True,
        "group": True,
        "MAT": ":.2f",
        "MAP": ":.0f",
        "gcc_norm_amplitude": ":.2f" if "gcc_norm_amplitude" in d.columns else False,
        "transition_50_doy": ":.0f" if "transition_50_doy" in d.columns else False,
    }
    # prune False entries
    hover_cols = {k: v for k, v in hover_cols.items() if v is not False}

    fig = px.scatter_geo(
        d,
        lat="lat", lon="lon",
        color="MAT",                # continuous color (cool -> warm)
        color_continuous_scale="Turbo",
        size="size_px",             # already sqrt-scaled proxy
        size_max=size_max,
        symbol="group",             # shape by PFT
        symbol_map=symbol_map,
        hover_name="site",
        hover_data=hover_cols,
        projection="natural earth",
        title="Sites: color = MAT (°C), size = √MAP (mm), shape = Photosynthetic Type",
    )

    # Layout tweaks
    fig.update_layout(
        legend=dict(
            title="Photosynthetic Type",
            orientation="h",
            yanchor="bottom", y=1.02,   # put legend above the plot
            xanchor="center", x=0.5,    # center it
            bgcolor="rgba(255,255,255,0.7)",
            bordercolor="rgba(0,0,0,0.2)", borderwidth=1,
        ),
        coloraxis_colorbar=dict(
            title="MAT (°C)",
            x=1.03, y=0.5,              # push colorbar a bit to the right
            len=0.8,                    # shorten so it never hits the legend
            thickness=14,
            outlinewidth=0
        ),
        margin=dict(l=10, r=90, t=80, b=10)  # extra room on right & top
    )

    # Better marker outlines
    fig.update_traces(marker=dict(line=dict(width=0.6, color="black"), opacity=0.9))

    # Save to a self-contained HTML
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.write_html(OUT_HTML, include_plotlyjs="cdn")   # small file; loads plotly from CDN
    print(f"✓ Wrote {OUT_HTML}")
    print("Open it in your browser and hover/zoom/pan. "
          "Tip: click legend items to hide/show groups; double-click to isolate one group.")

if __name__ == "__main__":
    main()
