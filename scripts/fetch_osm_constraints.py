"""Fetch, rasterize, and visualize OpenStreetMap Tier 1+2 control layers for all 3 corridors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.terrain import CorridorTerrain, OSMConstraints, fetch_and_rasterize_osm_constraints


def main() -> int:
    spec_path = ROOT / "data" / "corridors" / "corridors_spec.json"
    osm_dir = ROOT / "data" / "osm"
    fig_path = ROOT / "experiments" / "phase2_osm_constraints_overview.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    with spec_path.open("r", encoding="utf-8") as fh:
        spec = json.load(fh)

    panels: list[tuple[dict, CorridorTerrain, OSMConstraints, dict]] = []
    for corr in spec["corridors"]:
        dem_tif = ROOT / corr["local_dem_tif"]
        print(f"Fetching OSM layers for {corr['id']}...")
        osm_tif, summary = fetch_and_rasterize_osm_constraints(corr, dem_tif, osm_dir)
        corr["local_osm_tif"] = str(osm_tif.relative_to(ROOT)).replace("\\", "/")
        corr["osm_feature_counts"] = summary["feature_counts"]
        corr["osm_coverage_pct"] = summary["coverage_pct"]
        print(
            f"  -> Features: streams={summary['feature_counts']['stream_features']}, "
            f"rivers={summary['feature_counts']['river_features']}, "
            f"built={summary['feature_counts']['built_features']}, "
            f"sensitive={summary['feature_counts']['sensitive_features']}, "
            f"roads={summary['feature_counts']['major_road_features']}, "
            f"rail={summary['feature_counts']['railway_features']}"
        )
        print(f"     Coverage: {summary['coverage_pct']}")
        panels.append((corr, CorridorTerrain(dem_tif), OSMConstraints(osm_tif), summary))

    with spec_path.open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=200)
    ls = LightSource(azdeg=315, altdeg=45)
    titles = [
        "Corridor A: Moderate Hills",
        "Corridor B: Rugged Mountain",
        "Corridor C: Deep Canyon",
    ]
    for ax, (corr, terrain, osm, summary), title in zip(axes, panels, titles):
        extent = [terrain.xs[0] / 1000.0, terrain.xs[-1] / 1000.0, terrain.ys[0] / 1000.0, terrain.ys[-1] / 1000.0]
        rgb = ls.shade(terrain.elev, cmap=plt.cm.Greys, vert_exag=1.3, blend_mode="soft")
        ax.imshow(rgb, extent=extent, origin="lower", aspect="equal", alpha=0.85)

        # Build RGBA overlay (raster rows are top-to-bottom -> origin="upper")
        h, w = osm.shape
        overlay = np.zeros((h, w, 4), dtype=np.float32)
        overlay[osm.sensitive > 0] = [0.15, 0.68, 0.25, 0.45]
        overlay[osm.water == 1] = [0.20, 0.78, 0.95, 0.65]
        overlay[osm.water == 2] = [0.05, 0.28, 0.85, 0.85]
        overlay[osm.built > 0] = [0.88, 0.22, 0.18, 0.72]
        overlay[osm.crossing == 1] = [0.58, 0.22, 0.78, 0.85]
        overlay[osm.crossing == 2] = [0.05, 0.05, 0.05, 0.95]
        ax.imshow(overlay, extent=extent, origin="upper", aspect="equal")

        ox, oy = corr["measured_dem_stats"]["od_utm_origin_m"]
        dx_pt, dy_pt = corr["measured_dem_stats"]["od_utm_dest_m"]
        ax.plot([ox / 1000.0, dx_pt / 1000.0], [oy / 1000.0, dy_pt / 1000.0], "y--", lw=1.6)
        ax.scatter([ox / 1000.0, dx_pt / 1000.0], [oy / 1000.0, dy_pt / 1000.0], c=["lime", "red"], s=45, zorder=5, edgecolors="k")

        fc = summary["feature_counts"]
        ax.set_title(
            f"{title}\n"
            f"Streams={fc['stream_features']} | Rivers={fc['river_features']} | Built={fc['built_features']}\n"
            f"Sensitive={fc['sensitive_features']} | Roads={fc['major_road_features']} | Rail={fc['railway_features']}",
            fontsize=8.8,
        )
        ax.set_xlabel(f"UTM Easting (km) [{corr['utm_epsg']}]", fontsize=8.5)
        ax.set_ylabel("UTM Northing (km)", fontsize=8.5)

    legend_handles = [
        Patch(facecolor=(0.20, 0.78, 0.95, 0.75), label="Streams (Culvert)"),
        Patch(facecolor=(0.05, 0.28, 0.85, 0.90), label="Major Rivers (Bridge)"),
        Patch(facecolor=(0.88, 0.22, 0.18, 0.8), label="Buildings / Residential"),
        Patch(facecolor=(0.15, 0.68, 0.25, 0.6), label="Protected / Amenities"),
        Patch(facecolor=(0.58, 0.22, 0.78, 0.9), label="Major Roads"),
        Patch(facecolor=(0.05, 0.05, 0.05, 0.95), label="Railways"),
        Line2D([0], [0], color="y", ls="--", lw=1.6, label="O-D Chord"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=7, frameon=True, fontsize=8.0)
    fig.suptitle("Phase 2.1 Verification: OpenStreetMap Tier 1 & Tier 2 Control Layers", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.07, 1.0, 0.94])
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved OSM overview figure to {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
