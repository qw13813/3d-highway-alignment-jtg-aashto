"""Download, reproject, and verify the 3 open-DEM study corridors (Phase 1.2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.terrain.dem_loader import CorridorTerrain, download_and_reproject_corridor_dem


def main() -> int:
    spec_path = ROOT / "data" / "corridors" / "corridors_spec.json"
    dem_dir = ROOT / "data" / "dem"
    fig_path = ROOT / "experiments" / "phase1_corridors_dem_overview.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    with spec_path.open("r", encoding="utf-8") as fh:
        spec = json.load(fh)

    terrains: list[tuple[dict, CorridorTerrain, dict]] = []
    for corr in spec["corridors"]:
        print(f"Fetching & reprojecting {corr['id']} ({corr['utm_epsg']})...")
        tif_path = download_and_reproject_corridor_dem(corr, dem_dir, target_res_m=30.0)
        terrain = CorridorTerrain(tif_path)
        stats = terrain.compute_corridor_stats(
            corr["origin_lat_lon"],
            corr["destination_lat_lon"],
        )
        corr["measured_dem_stats"] = stats
        corr["local_dem_tif"] = str(tif_path.relative_to(ROOT)).replace("\\", "/")
        terrains.append((corr, terrain, stats))
        print(
            f"  -> O-D {stats['od_straight_dist_km']} km | "
            f"Relief {stats['relief_m']} m | "
            f"Mean slope {stats['mean_slope_deg']} deg | "
            f"Mean TRI {stats['mean_tri_m']} m | "
            f"NaNs={stats['nodata_count']}"
        )

    # Check strict monotonic terrain ruggedness progression A < B < C
    s_list = [t[2] for t in terrains]
    monotonic_relief = s_list[0]["relief_m"] < s_list[1]["relief_m"] < s_list[2]["relief_m"]
    monotonic_slope = s_list[0]["mean_slope_deg"] < s_list[1]["mean_slope_deg"] < s_list[2]["mean_slope_deg"]
    monotonic_tri = s_list[0]["mean_tri_m"] < s_list[1]["mean_tri_m"] < s_list[2]["mean_tri_m"]
    zero_nans = all(s["nodata_count"] == 0 for s in s_list)

    if monotonic_relief and monotonic_slope and monotonic_tri and zero_nans:
        spec["metadata"]["status"] = "verified_dem_downloaded"
        print("VERDICT: All 3 corridors verified with strict monotonic ruggedness gradient A < B < C.")
    else:
        spec["metadata"]["status"] = "needs_corridor_adjustment"
        print(
            f"WARNING: Gradient check failed "
            f"(relief={monotonic_relief}, slope={monotonic_slope}, tri={monotonic_tri}, zero_nans={zero_nans})."
        )

    with spec_path.open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # Generate 3-panel verification figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=200)
    ls = LightSource(azdeg=315, altdeg=45)
    titles = [
        "Corridor A: Moderate Hills",
        "Corridor B: Rugged Mountain",
        "Corridor C: Deep Canyon / Alpine",
    ]
    for ax, (corr, terrain, stats), title in zip(axes, terrains, titles):
        extent = [terrain.xs[0] / 1000.0, terrain.xs[-1] / 1000.0, terrain.ys[0] / 1000.0, terrain.ys[-1] / 1000.0]
        elev_disp = np.nan_to_num(terrain.elev, nan=float(np.nanmean(terrain.elev)))
        rgb = ls.shade(elev_disp, cmap=plt.cm.terrain, vert_exag=1.5, blend_mode="soft")
        ax.imshow(rgb, extent=extent, origin="lower", aspect="equal")
        ax.contour(
            terrain.xs / 1000.0,
            terrain.ys / 1000.0,
            elev_disp,
            levels=10,
            colors="k",
            linewidths=0.35,
            alpha=0.45,
        )
        ox, oy = stats["od_utm_origin_m"]
        dx_pt, dy_pt = stats["od_utm_dest_m"]
        ax.plot([ox / 1000.0, dx_pt / 1000.0], [oy / 1000.0, dy_pt / 1000.0], "r--", lw=1.6, label="O-D Chord")
        ax.scatter([ox / 1000.0, dx_pt / 1000.0], [oy / 1000.0, dy_pt / 1000.0], c=["lime", "red"], s=45, zorder=5, edgecolors="k")
        ax.set_title(
            f"{title}\n"
            f"O-D: {stats['od_straight_dist_km']} km | Relief: {stats['relief_m']:.0f} m\n"
            f"Mean Slope: {stats['mean_slope_deg']:.1f}° | Mean TRI: {stats['mean_tri_m']:.1f} m",
            fontsize=9.5,
        )
        ax.set_xlabel(f"UTM Easting (km) [{corr['utm_epsg']}]", fontsize=8.5)
        ax.set_ylabel("UTM Northing (km)", fontsize=8.5)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Phase 1.2 Verification: Copernicus GLO-30 (30 m) Open-DEM Study Corridors", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved overview figure to {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
