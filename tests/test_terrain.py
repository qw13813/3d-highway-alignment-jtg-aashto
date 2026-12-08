"""Offline unit tests for downloaded UTM DEM corridors and terrain ruggedness gradient."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.terrain import CorridorTerrain


class TestPhase1CorridorDEMs(unittest.TestCase):
    def test_corridors_verified_and_monotonic_gradient(self) -> None:
        spec_path = ROOT / "data" / "corridors" / "corridors_spec.json"
        with spec_path.open("r", encoding="utf-8") as fh:
            spec = json.load(fh)

        self.assertEqual(spec["metadata"]["status"], "verified_dem_downloaded")

        overview_png = ROOT / "experiments" / "phase1_corridors_dem_overview.png"
        if overview_png.exists():
            self.assertGreater(overview_png.stat().st_size, 10_000)

        measured_list: list[dict] = []
        for corr in spec["corridors"]:
            tif_path = ROOT / corr["local_dem_tif"]
            self.assertTrue(tif_path.exists(), f"Missing DEM GeoTIFF: {tif_path}")

            terrain = CorridorTerrain(tif_path)
            self.assertEqual(str(terrain.crs), corr["utm_epsg"])
            self.assertEqual(int(np.isnan(terrain.elev).sum()), 0)

            stats = terrain.compute_corridor_stats(
                corr["origin_lat_lon"],
                corr["destination_lat_lon"],
            )
            self.assertEqual(stats["nodata_count"], 0)
            self.assertGreaterEqual(stats["od_straight_dist_km"], 10.0)
            self.assertLessEqual(stats["od_straight_dist_km"], 15.0)

            # Verify bilinear elevation sampling at origin, midpoint, and destination
            ox, oy = stats["od_utm_origin_m"]
            dx_pt, dy_pt = stats["od_utm_dest_m"]
            mid_z = terrain.sample_elevation(0.5 * (ox + dx_pt), 0.5 * (oy + dy_pt))
            self.assertTrue(np.isfinite(mid_z))

            measured_list.append(stats)

        # Strict monotonic progression A < B < C across relief, mean slope, and Riley TRI
        self.assertLess(measured_list[0]["relief_m"], measured_list[1]["relief_m"])
        self.assertLess(measured_list[1]["relief_m"], measured_list[2]["relief_m"])
        self.assertLess(measured_list[0]["mean_slope_deg"], measured_list[1]["mean_slope_deg"])
        self.assertLess(measured_list[1]["mean_slope_deg"], measured_list[2]["mean_slope_deg"])
        self.assertLess(measured_list[0]["mean_tri_m"], measured_list[1]["mean_tri_m"])
        self.assertLess(measured_list[1]["mean_tri_m"], measured_list[2]["mean_tri_m"])


if __name__ == "__main__":
    unittest.main()
