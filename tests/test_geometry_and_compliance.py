"""Unit tests for 3D geometry accuracy, clause-level compliance, and OSM alignment."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.geometry import (
    Alignment3D,
    HorizontalAlignment,
    HorizontalCurveSpec,
    VerticalAlignment,
    VerticalPVI,
)
from src.standards import (
    build_ablation_profile,
    check_alignment_compliance,
    load_standard_profile,
)
from src.terrain import CorridorTerrain, OSMConstraints


class TestGeometryEngine(unittest.TestCase):
    def test_clothoid_and_circular_curve_analytical_continuity(self) -> None:
        # 60-deg right turn at (2000, 0) -> (2000 + 2000*cos(-60), 2000*sin(-60))
        R = 400.0
        Ls = 80.0
        delta_rad = math.radians(60.0)
        p_approx = (Ls**2) / (24.0 * R)
        q_approx = 0.5 * Ls

        pi_xy = (2000.0, 0.0)
        dest_xy = (2000.0 + 2000.0 * math.cos(-delta_rad), 2000.0 * math.sin(-delta_rad))
        h = HorizontalAlignment(
            origin_xy=(0.0, 0.0),
            dest_xy=dest_xy,
            curves=[HorizontalCurveSpec(pi_xy=pi_xy, radius_m=R, spiral_len_m=Ls)],
        )
        self.assertTrue(h.is_geometrically_valid, h.geometry_errors)
        cv = h.curves[0]

        self.assertAlmostEqual(cv.shift_p_m, p_approx, delta=0.02)
        self.assertAlmostEqual(cv.tangent_offset_q_m, q_approx, delta=0.05)
        expected_Lc = R * (delta_rad - Ls / R)
        self.assertAlmostEqual(cv.circular_len_m, expected_Lc, delta=1e-4)
        self.assertAlmostEqual(cv.total_curve_len_m, expected_Lc + 2.0 * Ls, delta=1e-4)

        # Verify sub-millimeter position & sub-1e-4 rad heading continuity at TS, SC, CS, ST
        eps = 1e-4
        for sta in (cv.ts_station_m, cv.sc_station_m, cv.cs_station_m, cv.st_station_m):
            ev = h.evaluate_at_stations(np.array([sta - eps, sta, sta + eps]))
            pos_jump_1 = math.hypot(ev.x[1] - ev.x[0], ev.y[1] - ev.y[0])
            pos_jump_2 = math.hypot(ev.x[2] - ev.x[1], ev.y[2] - ev.y[1])
            self.assertLess(abs(pos_jump_1 - eps), 1e-3)
            self.assertLess(abs(pos_jump_2 - eps), 1e-3)
            hdg_diff = abs(ev.heading_rad[2] - ev.heading_rad[0])
            self.assertLess(hdg_diff, 1e-3)

    def test_pure_circular_curve_zero_spiral(self) -> None:
        h = HorizontalAlignment(
            origin_xy=(0.0, 0.0),
            dest_xy=(3000.0, 1500.0),
            curves=[HorizontalCurveSpec(pi_xy=(1500.0, 0.0), radius_m=300.0, spiral_len_m=0.0)],
        )
        self.assertTrue(h.is_geometrically_valid)
        self.assertEqual(h.curves[0].spiral_len_m, 0.0)
        samp = h.sample(ds=20.0)
        self.assertAlmostEqual(samp.s[-1], h.total_length_m, delta=1e-6)

    def test_parabolic_vertical_curve_accuracy(self) -> None:
        # Start 100 m -> PVI(1000, 140) -> End(2000, 120): g1 = +4%, g2 = -2%, A = 6%, K = 50 -> Lv = 300 m
        v = VerticalAlignment(
            start_elev_m=100.0,
            end_elev_m=120.0,
            total_length_m=2000.0,
            pvis=[VerticalPVI(station_m=1000.0, elev_m=140.0, k_value_m_per_pct=50.0)],
        )
        self.assertTrue(v.is_geometrically_valid)
        cv = v.curves[0]
        self.assertEqual(cv.curve_type, "CREST")
        self.assertAlmostEqual(cv.length_m, 300.0)
        self.assertAlmostEqual(cv.bvc_station_m, 850.0)
        self.assertAlmostEqual(cv.evc_station_m, 1150.0)

        # At PVI station (x = Lv/2 = 150 m), parabola offset e = A*Lv/800 = 6*300/800 = 2.25 m
        ev = v.sample(np.array([850.0, 1000.0, 1150.0]))
        self.assertAlmostEqual(ev.z_design[0], 134.0, delta=1e-6)
        self.assertAlmostEqual(ev.z_design[1], 140.0 - 2.25, delta=1e-6)
        self.assertAlmostEqual(ev.z_design[2], 137.0, delta=1e-6)
        self.assertAlmostEqual(ev.grade_pct[0], 4.0, delta=1e-6)
        self.assertAlmostEqual(ev.grade_pct[1], 1.0, delta=1e-6)
        self.assertAlmostEqual(ev.grade_pct[2], -2.0, delta=1e-6)


class TestStandardDiscrimination(unittest.TestCase):
    def setUp(self) -> None:
        self.jtg = load_standard_profile("JTG_LIMIT")
        self.aashto = load_standard_profile("AASHTO_MIN")

    def _baseline_valid_v(self, total_len: float) -> VerticalAlignment:
        return VerticalAlignment(
            start_elev_m=500.0,
            end_elev_m=500.0 + 0.02 * total_len,
            total_length_m=total_len,
            pvis=[],
        )

    def test_g2_radius_and_no_spiral_discrimination(self) -> None:
        # 65-deg deflection with R=235 m -> L_c = 266.6 m (>= 240 m AASHTO 3V), no spiral
        h = HorizontalAlignment(
            origin_xy=(0.0, 0.0),
            dest_xy=(1500.0 + 1500.0 * math.cos(math.radians(65.0)), 1500.0 * math.sin(math.radians(65.0))),
            curves=[HorizontalCurveSpec(pi_xy=(1500.0, 0.0), radius_m=235.0, spiral_len_m=0.0)],
        )
        v = self._baseline_valid_v(h.total_length_m)
        rep_a = check_alignment_compliance(h, v, self.aashto)
        rep_j = check_alignment_compliance(h, v, self.jtg)
        self.assertTrue(rep_a.is_feasible, rep_a.violations_by_group)
        self.assertFalse(rep_j.is_feasible)
        self.assertIn("G2", rep_j.violations_by_group)

    def test_g3_same_dir_tangent_discrimination(self) -> None:
        # Two gentle right turns separated by ~300 m straight tangent (< 480 m 6V)
        h = HorizontalAlignment(
            origin_xy=(0.0, 0.0),
            dest_xy=(3200.0, -2400.0),
            curves=[
                HorizontalCurveSpec(pi_xy=(1200.0, 0.0), radius_m=600.0, spiral_len_m=90.0),
                HorizontalCurveSpec(pi_xy=(1900.0, -400.0), radius_m=600.0, spiral_len_m=90.0),
            ],
        )
        self.assertTrue(h.is_geometrically_valid, h.geometry_errors)
        tan_mid = h.tangents[1].length_m
        self.assertLess(tan_mid, 480.0)
        self.assertGreater(tan_mid, 100.0)

        v = self._baseline_valid_v(h.total_length_m)
        rep_a = check_alignment_compliance(h, v, self.aashto)
        rep_j = check_alignment_compliance(h, v, self.jtg)
        self.assertTrue(rep_a.is_feasible, rep_a.violations_by_group)
        self.assertFalse(rep_j.is_feasible)
        self.assertIn("G3", rep_j.violations_by_group)

    def test_g4_continuous_downhill_table_8_3_5_discrimination(self) -> None:
        # 7.5 km straight corridor descending continuously at -4.0% (drop = 300 m > Table 8.3.5 limit 6.8 km / 270 m)
        h = HorizontalAlignment(origin_xy=(0.0, 0.0), dest_xy=(7500.0, 0.0), curves=[])
        v = VerticalAlignment(
            start_elev_m=1000.0,
            end_elev_m=700.0,
            total_length_m=7500.0,
            pvis=[],
        )
        rep_a = check_alignment_compliance(h, v, self.aashto)
        rep_j = check_alignment_compliance(h, v, self.jtg)
        self.assertTrue(rep_a.is_feasible, rep_a.violations_by_group)
        self.assertFalse(rep_j.is_feasible)
        self.assertIn("G4", rep_j.violations_by_group)

    def test_g5_crest_k_discrimination_and_ablation_swap(self) -> None:
        # Crest K = 27 passes AASHTO (K_min=26), fails JTG_LIMIT (K_min=30)
        h = HorizontalAlignment(origin_xy=(0.0, 0.0), dest_xy=(2000.0, 0.0), curves=[])
        v = VerticalAlignment(
            start_elev_m=100.0,
            end_elev_m=100.0,
            total_length_m=2000.0,
            pvis=[VerticalPVI(station_m=1000.0, elev_m=130.0, k_value_m_per_pct=27.0)],
        )
        rep_a = check_alignment_compliance(h, v, self.aashto)
        rep_j = check_alignment_compliance(h, v, self.jtg)
        self.assertTrue(rep_a.is_feasible, rep_a.violations_by_group)
        self.assertFalse(rep_j.is_feasible)
        self.assertIn("G5", rep_j.violations_by_group)

        # Ablation profile: AASHTO base with only G5 swapped from JTG catches K=27
        hybrid_g5 = build_ablation_profile("AASHTO_MIN", "JTG_LIMIT", ["G5"])
        rep_h = check_alignment_compliance(h, v, hybrid_g5)
        self.assertFalse(rep_h.is_feasible)
        self.assertIn("G5", rep_h.violations_by_group)

    def test_g6_tunnel_grade_discrimination(self) -> None:
        h = HorizontalAlignment(origin_xy=(0.0, 0.0), dest_xy=(2000.0, 0.0), curves=[])
        v = VerticalAlignment(
            start_elev_m=500.0,
            end_elev_m=576.0,  # +3.8% uniform grade
            total_length_m=2000.0,
            pvis=[],
        )
        terrain = CorridorTerrain(ROOT / "data/dem/corridor_A_moderate_hills_utm.tif")
        # Shift alignment inside Corridor A bounds just for terrain sampling shape
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        ox, oy = spec["corridors"][0]["measured_dem_stats"]["od_utm_origin_m"]
        h_in_dem = HorizontalAlignment(origin_xy=(ox, oy), dest_xy=(ox + 2000.0, oy), curves=[])
        sampled = Alignment3D(h_in_dem, v).sample_on_terrain(terrain, ds=20.0)

        labels = ["SUBGRADE"] * len(sampled.s)
        # 500 m tunnel in middle [740 m .. 1240 m]
        for idx in range(len(sampled.s)):
            if 740.0 <= sampled.s[idx] <= 1240.0:
                labels[idx] = "TUNNEL"

        rep_a = check_alignment_compliance(h_in_dem, v, self.aashto, sampled_3d=sampled, structure_labels=labels)
        rep_j = check_alignment_compliance(h_in_dem, v, self.jtg, sampled_3d=sampled, structure_labels=labels)
        self.assertTrue(rep_a.is_feasible, rep_a.violations_by_group)
        self.assertFalse(rep_j.is_feasible)
        self.assertIn("G6", rep_j.violations_by_group)

    def test_phase34_g4_twoway_antidilution_and_g6_flat_tunnel(self) -> None:
        # 1) Dilution loophole: 4.5 km @ -5.0% followed by 6 km @ -0.3% must STILL fail Table 8.3.5
        h = HorizontalAlignment(origin_xy=(0.0, 0.0), dest_xy=(10500.0, 0.0), curves=[])
        v_dilute = VerticalAlignment(
            start_elev_m=1000.0,
            end_elev_m=1000.0 - 4500.0 * 0.05 - 6000.0 * 0.003,
            total_length_m=10500.0,
            pvis=[VerticalPVI(station_m=4500.0, elev_m=775.0, k_value_m_per_pct=40.0)],
        )
        rep_dil = check_alignment_compliance(h, v_dilute, self.jtg)
        self.assertFalse(rep_dil.is_feasible)
        self.assertIn("G4", rep_dil.violations_by_group)

        # 2) Two-way symmetry: reversing direction (+5.0% upgrade followed by +0.3%) also caught by D->O Table 8.3.5
        v_rev = VerticalAlignment(
            start_elev_m=757.0,
            end_elev_m=1000.0,
            total_length_m=10500.0,
            pvis=[VerticalPVI(station_m=6000.0, elev_m=775.0, k_value_m_per_pct=40.0)],
        )
        rep_rev = check_alignment_compliance(h, v_rev, self.jtg)
        self.assertFalse(rep_rev.is_feasible)
        self.assertIn("G4", rep_rev.violations_by_group)

        # 3) JTG_LIMIT small-deflection 4-deg curve with R=2500 m, L=174.5 m >= 140 m passes (no bogus 1000/4=250 m)
        h_small = HorizontalAlignment(
            origin_xy=(0.0, 0.0),
            dest_xy=(1500.0 + 1500.0 * math.cos(math.radians(4.0)), 1500.0 * math.sin(math.radians(4.0))),
            curves=[HorizontalCurveSpec(pi_xy=(1500.0, 0.0), radius_m=2500.0, spiral_len_m=0.0)],
        )
        v_flat2 = self._baseline_valid_v(h_small.total_length_m)
        rep_sm = check_alignment_compliance(h_small, v_flat2, self.jtg)
        self.assertTrue(rep_sm.is_feasible, rep_sm.violations_by_group)

        # 4) Tunnel 0.0% flat segment fails 0.3% minimum drainage grade even if another segment is 2.0%
        v_tun = VerticalAlignment(
            start_elev_m=100.0,
            end_elev_m=100.0 + 1000.0 * 0.02,
            total_length_m=2000.0,
            pvis=[VerticalPVI(station_m=1000.0, elev_m=100.0, k_value_m_per_pct=35.0)],
        )
        terrain = CorridorTerrain(ROOT / "data/dem/corridor_A_moderate_hills_utm.tif")
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        ox, oy = spec["corridors"][0]["measured_dem_stats"]["od_utm_origin_m"]
        h_t = HorizontalAlignment(origin_xy=(ox, oy), dest_xy=(ox + 2000.0, oy), curves=[])
        s_t = Alignment3D(h_t, v_tun).sample_on_terrain(terrain, ds=20.0)
        lbls = ["TUNNEL" if 300.0 <= sv <= 1500.0 else "SUBGRADE" for sv in s_t.s]
        rep_ft = check_alignment_compliance(h_t, v_tun, self.jtg, sampled_3d=s_t, structure_labels=lbls)
        self.assertFalse(rep_ft.is_feasible)
        self.assertIn("G6", rep_ft.violations_by_group)

    def test_phase35_g6_spiral_interval_portal_and_hv_symmetry(self) -> None:
        # 1) Tunnel portal at midpoint of an Ls=140 m spiral (70 m from TS and SC > 66.7 m) must trigger G6
        terrain = CorridorTerrain(ROOT / "data/dem/corridor_A_moderate_hills_utm.tif")
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        ox, oy = spec["corridors"][0]["measured_dem_stats"]["od_utm_origin_m"]
        h_sp = HorizontalAlignment(
            origin_xy=(ox, oy),
            dest_xy=(ox + 2600.0, oy + 600.0),
            curves=[HorizontalCurveSpec(pi_xy=(ox + 1400.0, oy), radius_m=500.0, spiral_len_m=140.0)],
        )
        self.assertTrue(h_sp.is_geometrically_valid, h_sp.geometry_errors)
        cv = h_sp.curves[0]
        s_mid_spiral = 0.5 * (cv.ts_station_m + cv.sc_station_m)
        v_ok = VerticalAlignment(
            start_elev_m=120.0,
            end_elev_m=120.0 + 0.015 * h_sp.total_length_m,
            total_length_m=h_sp.total_length_m,
            pvis=[],
        )
        samp_sp = Alignment3D(h_sp, v_ok).sample_on_terrain(terrain, ds=10.0)
        lbls_sp = ["TUNNEL" if (s_mid_spiral <= sv <= s_mid_spiral + 400.0) else "SUBGRADE" for sv in samp_sp.s]
        rep_sp = check_alignment_compliance(h_sp, v_ok, self.jtg, sampled_3d=samp_sp, structure_labels=lbls_sp)
        self.assertFalse(rep_sp.is_feasible)
        self.assertIn("G6", rep_sp.violations_by_group)

        # 2) G6 H-V coordination symmetry: sharp H-curve (R < 1.5 * 250 = 375 m) inside crest apex at TS vs ST
        h_sym = HorizontalAlignment(
            origin_xy=(0.0, 0.0),
            dest_xy=(1800.0, 1200.0),
            curves=[HorizontalCurveSpec(pi_xy=(1000.0, 0.0), radius_m=300.0, spiral_len_m=80.0)],
        )
        self.assertTrue(h_sym.is_geometrically_valid, h_sym.geometry_errors)
        cv_s = h_sym.curves[0]
        self.assertLess(cv_s.total_curve_len_m, 560.0)
        v_at_ts = VerticalAlignment(
            start_elev_m=100.0,
            end_elev_m=100.0,
            total_length_m=h_sym.total_length_m,
            pvis=[VerticalPVI(station_m=cv_s.ts_station_m, elev_m=100.0 + 0.03 * cv_s.ts_station_m, k_value_m_per_pct=120.0)],
        )
        v_at_st = VerticalAlignment(
            start_elev_m=100.0,
            end_elev_m=100.0,
            total_length_m=h_sym.total_length_m,
            pvis=[VerticalPVI(station_m=cv_s.st_station_m, elev_m=100.0 + 0.03 * cv_s.st_station_m, k_value_m_per_pct=120.0)],
        )
        rep_ts = check_alignment_compliance(h_sym, v_at_ts, self.jtg)
        rep_st = check_alignment_compliance(h_sym, v_at_st, self.jtg)
        self.assertIn("G6", rep_ts.violations_by_group)
        self.assertIn("G6", rep_st.violations_by_group)

        # 3) Mainline hairpin U-turn (>105 deg deflection) flagged under G2
        h_hp = HorizontalAlignment(
            origin_xy=(0.0, 0.0),
            dest_xy=(3000.0, 0.0),
            curves=[HorizontalCurveSpec(pi_xy=(1500.0, 4200.0), radius_m=500.0, spiral_len_m=80.0)],
        )
        self.assertTrue(h_hp.is_geometrically_valid, h_hp.geometry_errors)
        self.assertGreater(h_hp.curves[0].delta_deg, 120.0)
        rep_hp = check_alignment_compliance(h_hp, self._baseline_valid_v(h_hp.total_length_m), self.jtg)
        self.assertFalse(rep_hp.is_feasible)
        self.assertIn("G2", rep_hp.violations_by_group)


class TestOSMConstraintsAlignment(unittest.TestCase):
    def test_osm_rasters_match_dem_grids_and_sample_cleanly(self) -> None:
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        overview = ROOT / "experiments/phase2_osm_constraints_overview.png"
        if overview.exists():
            self.assertGreater(overview.stat().st_size, 10_000)

        for corr in spec["corridors"]:
            dem_path = ROOT / corr["local_dem_tif"]
            osm_path = ROOT / corr["local_osm_tif"]
            self.assertTrue(osm_path.exists(), f"Missing OSM GeoTIFF: {osm_path}")

            with rasterio.open(dem_path) as dem_src, rasterio.open(osm_path) as osm_src:
                self.assertEqual((osm_src.height, osm_src.width), (dem_src.height, dem_src.width))
                self.assertEqual(osm_src.crs, dem_src.crs)
                self.assertEqual(osm_src.transform, dem_src.transform)
                self.assertEqual(osm_src.count, 4)

            ter = CorridorTerrain(dem_path)
            osm = OSMConstraints(osm_path)
            # Zero pixel-center offset between CorridorTerrain and OSM GeoTIFF bounds
            self.assertAlmostEqual(ter.xs[0] - 0.5 * ter.dx, ter.bounds.left, delta=1e-6)
            self.assertAlmostEqual(ter.ys[-1] + 0.5 * ter.dy, ter.bounds.top, delta=1e-6)
            ox, oy = corr["measured_dem_stats"]["od_utm_origin_m"]
            dx_pt, dy_pt = corr["measured_dem_stats"]["od_utm_dest_m"]
            xs = np.linspace(ox, dx_pt, 50)
            ys = np.linspace(oy, dy_pt, 50)
            w, b, s, c = osm.sample_masks(xs, ys)
            self.assertEqual(len(w), 50)
            self.assertTrue(set(np.unique(w)).issubset({0, 1, 2}))
            self.assertTrue(set(np.unique(c)).issubset({0, 1, 2}))
            fc = corr["osm_feature_counts"]
            self.assertIn("stream_features", fc)
            self.assertIn("river_features", fc)


if __name__ == "__main__":
    unittest.main()
