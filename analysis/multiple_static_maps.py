# analysis/small_multiples_static.py
import os
import glob
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio

OUT_DIR = "./output"
ORG_DIR = "./organized_data"
METRICS_PATH = os.path.join(OUT_DIR, "site_metrics.csv")
OUT_PNG = os.path.join(OUT_DIR, "site_map_small_multiples.png")
OUT_PDF = os.path.join(OUT_DIR, "site_map_small_multiples.pdf")
OUT_HTML = os.path.join(OUT_DIR, "site_map_small_multiples.html")

# ---------- helpers ----------

def _load_coords_from_org(org_dir: str) -> dict:
    """Scan ./organized_data/<site>/metadata/*_meta.json for Latitude/Longitude."""
    coords = {}
    if not os.path.isdir(org_dir):
        return coords
    for site in sorted(os.listdir(org_dir)):
        sdir = os.path.join(org_dir, site)
        if not os.path.isdir(sdir):
            continue
        for mf in glob.glob(os.path.join(sdir, "metadata", "*_meta.json")):
            try:
                with open(mf) as f:
                    data = json.load(f)
            except Exception:
                continue
            scopes = [data]
            if isinstance(data.get("phenocam_site"), dict):
                scopes.append(data["phenocam_site"])
            lat = lon = None
            for scope in scopes:
                if isinstance(scope, dict):
                    lat = lat or scope.get("Latitude") or scope.get("lat") or scope.get("LATITUDE")
                    lon = lon or scope.get("Longitude") or scope.get("lon") or scope.get("LONGITUDE")
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                coords[site] = (float(lat), float(lon))
                break
    return coords

def _sqrt_size(map_mm: pd.Series, k: float = 0.10) -> pd.Series:
    """Sqrt scale marker size from MAP (mm). Tune k for overall size."""
    s = pd.to_numeric(map_mm, errors="coerce").fillna(0).clip(lower=0)
    return k * np.sqrt(s)

# ---------- main ----------

def main():
    if not os.path.exists(METRICS_PATH):
        raise SystemExit(f"Missing {METRICS_PATH}. Run your main phenology script first.")

    df = pd.read_csv(METRICS_PATH)

    # Backfill lat/lon from metadata if needed
    if not {"lat", "lon"}.issubset(df.columns):
        coord_map = _load_coords_from_org(ORG_DIR)
        df["lat"] = df["site"].map(lambda s: coord_map.get(s, (None, None))[0])
        df["lon"] = df["site"].map(lambda s: coord_map.get(s, (None, None))[1])

    # Keep rows with required fields
    req = ["site", "Photosynthetic_Type", "MAT", "MAP", "lat", "lon"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise SystemExit(f"Cannot build map; missing columns {missing}")
    d = df.dropna(subset=["MAT", "MAP", "lat", "lon"]).copy()
    if d.empty:
        raise SystemExit("After dropping rows without MAT/MAP/lat/lon, nothing remains to map.")

    # Normalize group labels and order
    def norm_group(x: str) -> str:
        s = (x or "").lower()
        if "mixed" in s: return "Mixed"
        if "c4" in s:    return "C4-dominant"
        if "c3" in s:    return "C3-dominant"
        return "Unknown"
    d["group"] = d["Photosynthetic_Type"].map(norm_group)
    d["group"] = pd.Categorical(d["group"],
        categories=["C3-dominant", "C4-dominant", "Mixed", "Unknown"], ordered=True)

    # Marker sizes
    d["size_px"] = _sqrt_size(d["MAP"], k=0.10)
    size_max = float(np.percentile(d["size_px"], 95) if len(d) > 10 else d["size_px"].max())
    size_max = max(size_max, 6.0)

    # Hover info (won’t show in PNG, but useful in fallback HTML)
    hover_cols = {
        "site": True,
        "group": True,
        "MAT": ":.2f",
        "MAP": ":.0f",
        "gcc_norm_amplitude": ":.2f" if "gcc_norm_amplitude" in d.columns else False,
        "transition_50_doy": ":.0f" if "transition_50_doy" in d.columns else False,
    }
    hover_cols = {k: v for k, v in hover_cols.items() if v is not False}

    # Build facet map
    fig = px.scatter_geo(
        d,
        lat="lat", lon="lon",
        color="MAT",
        color_continuous_scale="Turbo",
        size="size_px", size_max=size_max,
        hover_name="site", hover_data=hover_cols,
        projection="natural earth",
        facet_col="group", facet_col_wrap=2,
        category_orders={"group": ["C3-dominant", "C4-dominant", "Mixed", "Unknown"]},
        title="Small multiples by Photosynthetic Type — color = MAT (°C), size = √MAP (mm)",
    )

    # ---- Layout & styling for paper/slide deck (prevents clipping/overlap) ----

    # 1) Two-line title (centered), larger canvas & margins
    title_main = "Small multiples by Photosynthetic Type"
    title_sub  = "Color = MAT (°C), Size = √MAP (mm)"
    fig.update_layout(
        title=dict(text=f"{title_main}<br><sup>{title_sub}</sup>",
                x=0.5, xanchor="center"),
        width=1400, height=1000,                 # bigger canvas so nothing gets cut
        margin=dict(l=60, r=60, t=120, b=120),   # more room for titles & colorbar
        font=dict(size=16),
        showlegend=False,
        coloraxis_colorbar=dict(                 # bottom colorbar, safely below facets
            title="MAT (°C)",
            orientation="h",
            x=0.5, y=-0.17,                      # push a bit lower to avoid overlap
            xanchor="center", yanchor="top",
            len=0.5, thickness=18,
            outlinewidth=0
        ),
    )

    # 2) Clean facet labels (remove 'group=' and increase size)
    fig.for_each_annotation(
        lambda a: a.update(text=a.text.replace("group=", ""),
                        font=dict(size=18, color="#1f2a44"))
    )

    # 3) Consistent NA framing & gentle styling
    for geo in fig.select_geos():
        geo.update(
            scope="north america",
            showland=True, landcolor="rgb(240,240,240)",
            showcountries=True, countrycolor="rgb(200,200,200)",
            lakecolor="rgb(230, 235, 245)", showlakes=True,
            coastlinecolor="rgb(160,160,160)"
        )

    fig.update_traces(marker=dict(line=dict(width=0.7, color="black"), opacity=0.95))


    # Try static exports (PNG/PDF) via kaleido; else fallback to HTML
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        # Ensure kaleido is available
        pio.kaleido.scope.default_format = "png"
        fig.write_image(OUT_PNG, scale=3)  # high-res PNG
        print(f"✓ Wrote {OUT_PNG}")
        # Optional PDF (comment out if you don’t need it)
        try:
            fig.write_image(OUT_PDF, format="pdf")
            print(f"✓ Wrote {OUT_PDF}")
        except Exception:
            pass
    except Exception as e:
        print(f"⚠️ Could not export static image (kaleido missing?). {e}")
        fig.write_html(OUT_HTML, include_plotlyjs="cdn")
        print(f"→ Wrote fallback HTML: {OUT_HTML}\n"
              f"Install static export with:  pip install -U kaleido")

if __name__ == "__main__":
    main()
