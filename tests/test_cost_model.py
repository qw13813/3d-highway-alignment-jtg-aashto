"""Hand-calculation verification tests and real-corridor smoke benchmarks for `src/cost_model/`."""

import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np
from pyproj import CRS
import rasterio
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import evaluate_alignment_3d, load_cost_config
from src.geometry import (
    Alignment3D,
    HorizontalAlignment,
    VerticalAlignment,
    VerticalPVI,
)
from src.standards import load_standard_profile
from src.terrain import CorridorTerrain, OSMConstraints


class _SyntheticTerrain:
    """In-memory synthetic terrain surface compatible with `CorridorTerrain`."""

    def __init__(self, x_max: float, y_max: float, z_fn) -> None:
        self.xs = np.arange(-100.0, x_max + 120.0, 20.0, dtype=np.float64)
        self.ys = np.arange(-100.0, y_max + 120.0, 20.0, dtype=np.float64)
        self.dx = 20.0
        self.dy = 20.0
        self.crs = CRS.from_epsg(32617)
        xx, yy = np.meshgrid(self.xs, self.ys)
        self.elev = z_fn(xx, yy).astype(np.float64)
        self._interp = RegularGridInterpolator(
            (self.ys, self.xs), self.elev, bounds_error=False, fill_value=np.nan
        )
        dz_dy, dz_dx = np.gradient(self.elev, self.dy, self.dx)
        self._gx = RegularGridInterpolator((self.ys, self.xs), dz_dx, bounds_error=False, fill_value=0.0)
        self._gy = RegularGridInterpolator((self.ys, self.xs), dz_dy, bounds_error=False, fill_value=0.0)

    def sample_elevation(self, x, y):
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        vals = self._interp(np.column_stack([y_arr, x_arr]))
        return float(vals[0]) if np.ndim(x) == 0 else vals

    def sample_gradient(self, x, y):
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        pts = np.column_stack([y_arr, x_arr])
        return self._gx(pts), self._gy(pts)


class _SyntheticOSM:
    """In-memory synthetic OSM mask compatible with `OSMConstraints`."""

    def __init__(self, water_fn=None, road_fn=None) -> None:
        self.water_fn = water_fn
        self.road_fn = road_fn

    def sample_masks(self, x, y):
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        n = len(x_arr)
        water_code = self.water_fn(x_arr, y_arr) if self.water_fn is not None else np.zeros(n, dtype=np.uint8)
        is_b = np.zeros(n, dtype=bool)
        is_s = np.zeros(n, dtype=bool)
        cc = self.road_fn(x_arr, y_arr) if self.road_fn is not None else np.zeros(n, dtype=np.uint8)
        return np.asarray(water_code, dtype=np.uint8), is_b, is_s, cc


class TestCostModelHandCalcs(unittest.TestCase):
    def setUp(self) -> None:
        self.jtg = load_standard_profile("JTG_LIMIT")
        self.aashto = load_standard_profile("AASHTO_MIN")
        self.cfg = load_cost_config()

    def test_flat_trapezoid_earthwork_exact(self) -> None:
        # 1000 m straight alignment, uniform 10 m fill over flat ground z=100 m
        # JTG_LIMIT: W = 24.5 m, m_f = 1.5 -> A = (24.5 + 1.5*10)*10 = 395 m2 -> V = 395,000 m3
        terrain = _SyntheticTerrain(1000.0, 200.0, lambda x, y: np.full_like(x, 100.0))
        h = HorizontalAlignment((0.0, 0.0), (1000.0, 0.0))
        v = VerticalAlignment(110.0, 110.0, 1000.0)
        ev = evaluate_alignment_3d(Alignment3D(h, v), terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)

        self.assertAlmostEqual(ev.cost.fill_volume_m3, 395_000.0, delta=400.0)
        self.assertAlmostEqual(ev.cost.cut_volume_m3, 0.0, delta=1e-6)
        self.assertAlmostEqual(ev.cost.slope_protection_cost_usd, 0.0, delta=1e-6)
        self.assertAlmostEqual(ev.cost.bridge_length_m, 0.0, delta=1e-6)
        self.assertAlmostEqual(ev.cost.tunnel_length_m, 0.0, delta=1e-6)

    def test_high_slope_thresholds_16m_fill_20m_cut(self) -> None:
        terrain = _SyntheticTerrain(1000.0, 200.0, lambda x, y: np.full_like(x, 100.0))
        h = HorizontalAlignment((0.0, 0.0), (1000.0, 0.0))

        ev_fill_15 = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(115.5, 115.5, 1000.0)),
            terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        ev_fill_17 = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(117.5, 117.5, 1000.0)),
            terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        self.assertEqual(ev_fill_15.cost.slope_protection_cost_usd, 0.0)
        self.assertGreater(ev_fill_17.cost.slope_protection_cost_usd, 0.0)
        self.assertAlmostEqual(ev_fill_17.earthwork.high_fill_length_m, 1000.0, delta=1e-6)

        ev_cut_19 = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(80.5, 80.5, 1000.0)),
            terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        ev_cut_22 = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(78.0, 78.0, 1000.0)),
            terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        self.assertEqual(ev_cut_19.cost.slope_protection_cost_usd, 0.0)
        self.assertGreater(ev_cut_22.cost.slope_protection_cost_usd, 0.0)
        self.assertAlmostEqual(ev_cut_22.earthwork.high_cut_length_m, 1000.0, delta=1e-6)

    def test_bridge_tunnel_triggers_min_lengths_and_osm_river(self) -> None:
        # 1) Valley (fill = 25 m > 20 m) over 400 m -> BRIDGE with h_pier = 25 m
        # 2) Ridge (cut = 35 m > 30 m) over 1500 m -> TUNNEL with 1.15x multiplier + 2 portals
        def terrain_fn(x, y):
            z = np.full_like(x, 100.0)
            z = np.where((x >= 300.0) & (x <= 700.0), 75.0, z)    # 25 m valley
            z = np.where((x >= 1000.0) & (x <= 2500.0), 135.0, z) # 35 m mountain ridge
            return z

        terrain = _SyntheticTerrain(3000.0, 200.0, terrain_fn)
        h = HorizontalAlignment((0.0, 0.0), (3000.0, 0.0))
        v = VerticalAlignment(100.0, 100.0, 3000.0)
        ev = evaluate_alignment_3d(Alignment3D(h, v), terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)

        self.assertEqual(len(ev.structures.bridges), 1)
        self.assertEqual(len(ev.structures.tunnels), 1)
        br = ev.structures.bridges[0]
        tun = ev.structures.tunnels[0]

        expected_u_br = 13500.0 + 380.0 * (25.0 - 20.0)
        self.assertAlmostEqual(br.cost_usd, br.length_m * expected_u_br, delta=1e-3)
        self.assertGreater(tun.length_m, 1000.0)
        expected_tun_cost = (1000.0 * 1.0 + (tun.length_m - 1000.0) * 1.15) * 19500.0 + 2.0 * 350000.0
        self.assertAlmostEqual(tun.cost_usd, expected_tun_cost, delta=1e-3)

        # 3) Isolated 40 m non-river fill spike -> reverted to SUBGRADE; 40 m river -> expanded >= 60 m BRIDGE
        spike_terrain = _SyntheticTerrain(
            1000.0, 200.0, lambda x, y: np.where((x >= 480.0) & (x <= 510.0), 75.0, 100.0)
        )
        h1 = HorizontalAlignment((0.0, 0.0), (1000.0, 0.0))
        v1 = VerticalAlignment(105.0, 105.0, 1000.0)
        ev_spike = evaluate_alignment_3d(Alignment3D(h1, v1), spike_terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)
        self.assertEqual(ev_spike.cost.bridge_length_m, 0.0)

        flat_terrain = _SyntheticTerrain(1000.0, 200.0, lambda x, y: np.full_like(x, 100.0))
        river_osm = _SyntheticOSM(water_fn=lambda x, y: np.where((x >= 490.0) & (x <= 510.0), 2, 0))
        ev_river = evaluate_alignment_3d(Alignment3D(h1, v1), flat_terrain, river_osm, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)
        self.assertGreaterEqual(ev_river.cost.bridge_length_m, 60.0)
        self.assertEqual(ev_river.structures.n_river_crossings, 1)

    def test_two_layer_soil_bedrock_split(self) -> None:
        # Flat terrain: d_soil = 4.5 m
        terrain = _SyntheticTerrain(1000.0, 200.0, lambda x, y: np.full_like(x, 100.0))
        h = HorizontalAlignment((0.0, 0.0), (1000.0, 0.0))

        # 2 m shallow cut (< 4.5 m overburden) -> 100% earth, zero rock
        ev_shallow = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(98.0, 98.0, 1000.0)),
            terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        self.assertGreater(ev_shallow.earthwork.earth_cut_volume_m3, 0.0)
        self.assertAlmostEqual(ev_shallow.earthwork.rock_cut_volume_m3, 0.0, delta=1e-6)

        # 15 m deep cut (d_soil=4.5 m, c_rock=10.5 m, W=24.5 m, m_ref=0.875)
        ev_deep = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(85.0, 85.0, 1000.0)),
            terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        expected_frac = ((24.5 + 0.875 * 10.5) * 10.5) / ((24.5 + 0.875 * 15.0) * 15.0)
        actual_frac = ev_deep.earthwork.rock_cut_volume_m3 / ev_deep.earthwork.cut_volume_m3
        self.assertAlmostEqual(actual_frac, expected_frac, delta=0.005)

        # Thinner soil cover (soil_depth_scale=0.5) increases rock volume & earthwork cost
        ev_rocky = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(85.0, 85.0, 1000.0)),
            terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0, soil_depth_scale=0.5,
        )
        self.assertGreater(ev_rocky.earthwork.rock_cut_volume_m3, ev_deep.earthwork.rock_cut_volume_m3)
        self.assertGreater(ev_rocky.cost.earthwork_cost_usd, ev_deep.cost.earthwork_cost_usd)

    def test_hydrology_stream_culvert_vs_major_river_bridge_setback(self) -> None:
        flat_terrain = _SyntheticTerrain(1000.0, 200.0, lambda x, y: np.full_like(x, 100.0))
        h = HorizontalAlignment((0.0, 0.0), (1000.0, 0.0))

        # Minor stream (water_code=1) with 5 m fill -> stays SUBGRADE, adds 1 culvert ($80,000)
        stream_osm = _SyntheticOSM(water_fn=lambda x, y: np.where((x >= 480.0) & (x <= 500.0), 1, 0))
        ev_stream = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(105.0, 105.0, 1000.0)),
            flat_terrain, stream_osm, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        self.assertEqual(ev_stream.cost.bridge_length_m, 0.0)
        self.assertEqual(ev_stream.structures.n_culverts, 1)
        self.assertAlmostEqual(ev_stream.cost.crossing_surcharge_usd, 80_000.0, delta=1e-6)

        # Major river (water_code=2, 40 m wide [480..520]) with 9 m fill (> 6.0 m flood + 2.5 m girder = 8.5 m):
        # Forced bridge expands by 30 m abutment setback on BOTH banks -> total span >= 100 m
        river_osm = _SyntheticOSM(water_fn=lambda x, y: np.where((x >= 480.0) & (x <= 520.0), 2, 0))
        ev_river_ok = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(109.0, 109.0, 1000.0)),
            flat_terrain, river_osm, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        self.assertGreaterEqual(ev_river_ok.cost.bridge_length_m, 100.0)
        self.assertEqual(ev_river_ok.structures.n_culverts, 0)
        self.assertAlmostEqual(ev_river_ok.structures.clearance_violation, 0.0, delta=1e-6)

        # Same major river with 4 m fill (< 6.0 m flood clearance) triggers clearance_violation
        ev_river_low = evaluate_alignment_3d(
            Alignment3D(h, VerticalAlignment(104.0, 104.0, 1000.0)),
            flat_terrain, river_osm, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0,
        )
        self.assertGreater(ev_river_low.structures.clearance_violation, 0.0)

    def test_exact_1d_mass_haul_balance(self) -> None:
        # First half [0, 500): uniform cut 5 m (z_ground = 105, z_design = 100)
        # Second half [500, 1000]: uniform fill 5 m (z_ground = 95, z_design = 100)
        # Use AASHTO with identical fill & cut slope (1:1.5 vs set equal via flat? JTG cut rock/soil mixes differ,
        # so verify exact zero imbalance on symmetric flat ground using equalized slope via custom profile copy)
        import copy
        prof = copy.deepcopy(self.jtg)
        prof.groups["G1"]["cut_slope_rock_ratio"] = 1.5
        prof.groups["G1"]["cut_slope_soil_ratio"] = 1.5
        cfg_1to1 = copy.deepcopy(self.cfg)
        cfg_1to1["structure_triggers"]["soil_shrinkage_factor"] = 1.0
        cfg_1to1["structure_triggers"]["rock_swell_factor"] = 1.0

        terrain = _SyntheticTerrain(
            1000.0, 200.0, lambda x, y: np.where(x < 500.0, 105.0, 95.0)
        )
        h = HorizontalAlignment((0.0, 0.0), (1000.0, 0.0))
        v = VerticalAlignment(100.0, 100.0, 1000.0)
        ev = evaluate_alignment_3d(Alignment3D(h, v), terrain, None, prof, "REGIME_CN_BASE", cfg_1to1, ds=20.0)

        # At station 500 m, terrain transitions; allow tiny single-station boundary tolerance
        self.assertAlmostEqual(ev.cost.cut_volume_m3, ev.cost.fill_volume_m3, delta=5000.0)
        # Average haul distance ~ 500 m -> excess over 100 m free haul ~ 0.4 km * balanced_volume * $1.1
        expected_haul = ev.earthwork.balanced_volume_m3 * 0.40 * 1.1 + ev.cost.net_imbalance_m3 * 5.5
        self.assertAlmostEqual(ev.cost.haul_cost_usd, expected_haul, delta=expected_haul * 0.08)

    def test_dual_regime_exact_ratios(self) -> None:
        # Mix of subgrade, bridge (400 m), and short tunnel (500 m <= 1000 m)
        def terrain_fn(x, y):
            z = np.full_like(x, 100.0)
            z = np.where((x >= 200.0) & (x <= 600.0), 75.0, z)
            z = np.where((x >= 1000.0) & (x <= 1500.0), 135.0, z)
            return z

        terrain = _SyntheticTerrain(2000.0, 200.0, terrain_fn)
        h = HorizontalAlignment((0.0, 0.0), (2000.0, 0.0))
        v = VerticalAlignment(100.0, 100.0, 2000.0)
        al = Alignment3D(h, v)

        ev_cn = evaluate_alignment_3d(al, terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)
        ev_intl = evaluate_alignment_3d(al, terrain, None, self.jtg, "REGIME_INTL_HIGH_STRUCT", self.cfg, ds=20.0)

        self.assertAlmostEqual(ev_intl.cost.earthwork_cost_usd, ev_cn.cost.earthwork_cost_usd, delta=1e-6)
        self.assertAlmostEqual(ev_intl.cost.haul_cost_usd, ev_cn.cost.haul_cost_usd, delta=1e-6)
        self.assertAlmostEqual(ev_intl.cost.pavement_cost_usd, ev_cn.cost.pavement_cost_usd, delta=1e-6)
        self.assertAlmostEqual(ev_intl.cost.bridge_cost_usd / ev_cn.cost.bridge_cost_usd, 1.30, delta=1e-6)
        self.assertAlmostEqual(ev_intl.cost.tunnel_cost_usd / ev_cn.cost.tunnel_cost_usd, 1.80, delta=1e-6)

    def test_real_corridor_end_to_end_smoke_and_speed(self) -> None:
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        for corr_idx in (1, 2):  # Corridor B (Colorado) and Corridor C (Qinling)
            corr = spec["corridors"][corr_idx]
            terrain = CorridorTerrain(ROOT / corr["local_dem_tif"])
            osm = OSMConstraints(ROOT / corr["local_osm_tif"])
            ox, oy = corr["measured_dem_stats"]["od_utm_origin_m"]
            dx_pt, dy_pt = corr["measured_dem_stats"]["od_utm_dest_m"]
            oz = corr["measured_dem_stats"]["origin_elev_m"]
            dz = corr["measured_dem_stats"]["dest_elev_m"]

            h = HorizontalAlignment((ox, oy), (dx_pt, dy_pt))
            mid_s = 0.5 * h.total_length_m
            mid_z = 0.5 * (oz + dz) + 40.0
            v = VerticalAlignment(
                oz, dz, h.total_length_m,
                pvis=[VerticalPVI(mid_s, mid_z, 35.0)],
            )
            al = Alignment3D(h, v)

            t0 = time.perf_counter()
            ev_cn = evaluate_alignment_3d(al, terrain, osm, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ev_intl = evaluate_alignment_3d(al, terrain, osm, self.aashto, "REGIME_INTL_HIGH_STRUCT", self.cfg, ds=20.0)

            self.assertTrue(np.isfinite(ev_cn.cost.total_cost_usd))
            self.assertGreater(ev_cn.cost.total_cost_usd, 1e6)
            self.assertGreater(ev_intl.cost.total_cost_usd, 1e6)
            self.assertLess(elapsed_ms, 100.0, f"Evaluation too slow: {elapsed_ms:.1f} ms")
            print(
                f"\n[Smoke {corr['id']}] time={elapsed_ms:.1f} ms | "
                f"CN+JTG total=${ev_cn.cost.total_cost_usd/1e6:.2f}M (BTR={ev_cn.cost.bridge_tunnel_ratio_pct:.1f}%) | "
                f"INTL+AASHTO total=${ev_intl.cost.total_cost_usd/1e6:.2f}M (BTR={ev_intl.cost.bridge_tunnel_ratio_pct:.1f}%)"
            )

    def test_mass_haul_direction_symmetry_and_sidehill_fairness(self) -> None:
        from src.cost_model.earthwork import _solve_1d_mass_haul

        stations = np.arange(0.0, 2000.0, 100.0)
        surplus = np.array([0, 5000, 0, 8000, 0, 0, 12000, 0, 3000, 0] * 2, dtype=np.float64)
        deficit = np.array([2000, 0, 6000, 0, 4000, 9000, 0, 5000, 0, 1000] * 2, dtype=np.float64)
        m1, imb1, cost1 = _solve_1d_mass_haul(stations, surplus, deficit, 100.0, 1.1, 5.5)
        m2, imb2, cost2 = _solve_1d_mass_haul(stations, surplus[::-1], deficit[::-1], 100.0, 1.1, 5.5)
        self.assertAlmostEqual(m1, m2, delta=1e-6)
        self.assertAlmostEqual(imb1, imb2, delta=1e-6)
        self.assertAlmostEqual(cost1, cost2, delta=1e-6)

        # Decoupled fill/cut cross-slope clamping: 27-deg side-hill fill (dz=+2 m) must give <= same fill for JTG vs AASHTO (narrower 23.4 m vs 24.5 m)
        slope_tan = math.tan(math.radians(27.0))
        terrain = _SyntheticTerrain(1000.0, 400.0, lambda x, y: 100.0 + slope_tan * y)
        h = HorizontalAlignment((0.0, 0.0), (1000.0, 0.0))
        v = VerticalAlignment(102.0, 102.0, 1000.0)
        al = Alignment3D(h, v)
        ev_j = evaluate_alignment_3d(al, terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)
        ev_a = evaluate_alignment_3d(al, terrain, None, self.aashto, "REGIME_CN_BASE", self.cfg, ds=20.0)
        self.assertLess(ev_a.cost.fill_volume_m3, ev_j.cost.fill_volume_m3)

    def test_safety_and_30yr_lcc_post_processor(self) -> None:
        from src.cost_model import evaluate_30yr_lcc, evaluate_operating_speed_safety

        terrain = _SyntheticTerrain(3000.0, 400.0, lambda x, y: np.where((x > 1000.0) & (x < 2200.0), 140.0, 100.0))
        h = HorizontalAlignment((0.0, 0.0), (3000.0, 0.0))
        v = VerticalAlignment(100.0, 100.0, 3000.0)
        al = Alignment3D(h, v)
        ev = evaluate_alignment_3d(al, terrain, None, self.jtg, "REGIME_CN_BASE", self.cfg, ds=20.0)
        saf = evaluate_operating_speed_safety(al, ev.sampled_3d, 80.0)
        self.assertEqual(saf.overall_lamm_tier, "GOOD")
        lcc_cn = evaluate_30yr_lcc(ev.cost, ev.structures, ev.sampled_3d, saf, "REGIME_CN_BASE")
        lcc_intl = evaluate_30yr_lcc(ev.cost, ev.structures, ev.sampled_3d, saf, "REGIME_INTL_HIGH_STRUCT")
        self.assertGreater(lcc_cn.om_30yr_pv_usd, 0.0)
        self.assertGreater(lcc_intl.agency_lcc_30yr_usd, lcc_cn.agency_lcc_30yr_usd)
        self.assertGreater(lcc_cn.total_social_lcc_30yr_usd, lcc_cn.agency_lcc_30yr_usd)

    def test_phase35_nan_guard_cut_continuity_binned_symmetry_and_3d_safety_lcc(self) -> None:
        from src.cost_model import evaluate_30yr_lcc, evaluate_operating_speed_safety
        from src.cost_model.earthwork import _solve_1d_mass_haul
        from src.geometry import HorizontalCurveSpec

        # 1) Out-of-bounds DEM NaN yields finite penalized cost and is_feasible=False
        terrain_oob = _SyntheticTerrain(800.0, 200.0, lambda x, y: np.full_like(x, 100.0))
        h_oob = HorizontalAlignment((0.0, 0.0), (1400.0, 0.0))
        v_oob = VerticalAlignment(100.0, 100.0, 1400.0)
        ev_oob = evaluate_alignment_3d(Alignment3D(h_oob, v_oob), terrain_oob, None, self.jtg, "REGIME_CN_BASE", self.cfg)
        self.assertTrue(math.isfinite(ev_oob.cost.total_cost_usd))
        self.assertTrue(math.isfinite(ev_oob.penalized_objective_usd))
        self.assertFalse(ev_oob.compliance.is_feasible)
        self.assertIn("BOUNDARY", ev_oob.compliance.violations_by_group)

        # 2) Pure-cut / side-hill 2 cm boundary transition is continuous (<10% volume jump)
        slope_k = 0.65
        b_half = 0.5 * self.aashto.group("G1")["subgrade_width_m"]
        h_thresh = -slope_k * b_half
        terrain_sh = _SyntheticTerrain(600.0, 400.0, lambda x, y: 100.0 + slope_k * y)
        h_sh = HorizontalAlignment((0.0, 0.0), (600.0, 0.0))
        ev_above = evaluate_alignment_3d(
            Alignment3D(h_sh, VerticalAlignment(100.0 + h_thresh + 0.01, 100.0 + h_thresh + 0.01, 600.0)),
            terrain_sh, None, self.aashto, "REGIME_CN_BASE", self.cfg,
        )
        ev_below = evaluate_alignment_3d(
            Alignment3D(h_sh, VerticalAlignment(100.0 + h_thresh - 0.01, 100.0 + h_thresh - 0.01, 600.0)),
            terrain_sh, None, self.aashto, "REGIME_CN_BASE", self.cfg,
        )
        rel_jump = abs(ev_below.cost.cut_volume_m3 - ev_above.cost.cut_volume_m3) / max(ev_above.cost.cut_volume_m3, 1.0)
        self.assertLess(rel_jump, 0.10, f"Unexpected boundary cut jump: {rel_jump:.3f}")

        # 3) Binned 100 m mass-haul on non-multiple length (L=13,537 m, >4000 pairs) is O->D / D->O symmetric
        stations = np.linspace(0.0, 13537.0, 200)
        rng = np.random.default_rng(9)
        raw = rng.uniform(-5000.0, 5000.0, size=200)
        sup = np.maximum(0.0, raw)
        def_ = np.maximum(0.0, -raw)
        m_f, imb_f, c_f = _solve_1d_mass_haul(stations, sup, def_, 100.0, 1.1, 5.5)
        m_r, imb_r, c_r = _solve_1d_mass_haul(stations, sup[::-1], def_[::-1], 100.0, 1.1, 5.5)
        self.assertLess(abs(c_f - c_r) / max(c_f, 1.0), 1e-6)
        self.assertLess(abs(m_f - m_r) / max(m_f, 1.0), 1e-6)
        self.assertAlmostEqual(imb_f, imb_r, delta=1e-3)

        # 4) 3D V85 gives non-constant crit1 (!= 10.0) and detects heavy-truck crawl on steep grades
        terrain_st = _SyntheticTerrain(4000.0, 1000.0, lambda x, y: np.full_like(x, 100.0))
        h_cv = HorizontalAlignment(
            (0.0, 0.0), (3500.0, 1200.0),
            curves=[HorizontalCurveSpec(pi_xy=(1800.0, 0.0), radius_m=260.0, spiral_len_m=80.0)],
        )
        v_gentle = VerticalAlignment(100.0, 100.0 + 0.020 * h_cv.total_length_m, h_cv.total_length_m)
        ev_gn = evaluate_alignment_3d(Alignment3D(h_cv, v_gentle), terrain_st, None, self.jtg, "REGIME_CN_BASE", self.cfg)
        saf_gn = evaluate_operating_speed_safety(Alignment3D(h_cv, v_gentle), ev_gn.sampled_3d, 80.0)
        self.assertLess(saf_gn.max_truck_speed_drop_kmh, 15.0)
        self.assertEqual(saf_gn.truck_diff_tier, "GOOD")

        v_steep = VerticalAlignment(100.0, 100.0 + 0.055 * h_cv.total_length_m, h_cv.total_length_m)
        ev_st = evaluate_alignment_3d(Alignment3D(h_cv, v_steep), terrain_st, None, self.jtg, "REGIME_CN_BASE", self.cfg)
        saf_st = evaluate_operating_speed_safety(Alignment3D(h_cv, v_steep), ev_st.sampled_3d, 80.0)
        self.assertNotAlmostEqual(saf_st.lamm_crit1_max_diff_kmh, 10.0, delta=0.5)
        self.assertGreater(saf_st.max_car_truck_speed_diff_kmh, 25.0)
        self.assertGreater(saf_st.max_truck_speed_drop_kmh, 25.0)
        self.assertEqual(saf_st.truck_diff_tier, "POOR")

        # 5) LCC keeps user_cost decoupled from structural regime when comparing CN_BASE vs INTL_HIGH_STRUCT
        lcc_cn = evaluate_30yr_lcc(ev_st.cost, ev_st.structures, ev_st.sampled_3d, saf_st, "REGIME_CN_BASE", cost_cfg=self.cfg)
        lcc_intl = evaluate_30yr_lcc(ev_st.cost, ev_st.structures, ev_st.sampled_3d, saf_st, "REGIME_INTL_HIGH_STRUCT", cost_cfg=self.cfg)
        self.assertAlmostEqual(lcc_cn.user_cost_30yr_pv_usd, lcc_intl.user_cost_30yr_pv_usd, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
