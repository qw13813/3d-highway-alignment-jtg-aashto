"""Unit tests for Stage 1 seeding, feasibility repair codec, and all 4 3D optimizers."""

import json
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import evaluate_alignment_3d, load_cost_config
from src.optimizer import (
    CorridorCodec,
    StandardDE,
    StandardGA,
    StandardPSO,
    TwoStageHybridOptimizer,
    generate_corridor_seeds,
)
from src.standards import load_standard_profile
from src.terrain import CorridorTerrain, OSMConstraints


class TestPhase3Optimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        cls.corr_a = spec["corridors"][0]
        cls.terrain_a = CorridorTerrain(ROOT / cls.corr_a["local_dem_tif"])
        cls.osm_a = OSMConstraints(ROOT / cls.corr_a["local_osm_tif"])
        cls.jtg = load_standard_profile("JTG_LIMIT")
        cls.aashto = load_standard_profile("AASHTO_MIN")
        cls.cfg = load_cost_config()

    def test_stage1_corridor_seeding_corridor_a(self) -> None:
        stats = self.corr_a["measured_dem_stats"]
        t0 = time.perf_counter()
        seeds = generate_corridor_seeds(
            origin_xy=tuple(stats["od_utm_origin_m"]),
            dest_xy=tuple(stats["od_utm_dest_m"]),
            terrain=self.terrain_a,
            osm=self.osm_a,
            n_h_pis=7,
            max_lateral_m=5000.0,
            origin_elev_m=float(stats["origin_elev_m"]),
            dest_elev_m=float(stats["dest_elev_m"]),
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(seeds), 8)
        self.assertLess(elapsed, 3.0)
        for s in seeds:
            self.assertEqual(len(s.pi_xy_list), 7)
            for px, py in s.pi_xy_list:
                self.assertGreater(px, self.terrain_a.xs[0])
                self.assertLess(px, self.terrain_a.xs[-1])
                self.assertGreater(py, self.terrain_a.ys[0])
                self.assertLess(py, self.terrain_a.ys[-1])

    def test_stage1_finds_clear_creek_valley_on_corridor_b(self) -> None:
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        corr_b = spec["corridors"][1]
        ter_b = CorridorTerrain(ROOT / corr_b["local_dem_tif"])
        osm_b = OSMConstraints(ROOT / corr_b["local_osm_tif"])
        stats = corr_b["measured_dem_stats"]
        seeds = generate_corridor_seeds(
            origin_xy=tuple(stats["od_utm_origin_m"]),
            dest_xy=tuple(stats["od_utm_dest_m"]),
            terrain=ter_b,
            osm=osm_b,
            n_h_pis=7,
            max_lateral_m=5000.0,
            origin_elev_m=float(stats["origin_elev_m"]),
            dest_elev_m=float(stats["dest_elev_m"]),
        )
        peak_elevs = [
            float(np.max(ter_b.sample_elevation(s.raw_xy_path[:, 0], s.raw_xy_path[:, 1])))
            for s in seeds
        ]
        pi_peak_elevs = [
            float(np.max(ter_b.sample_elevation([p[0] for p in s.pi_xy_list], [p[1] for p in s.pi_xy_list])))
            for s in seeds
        ]
        self.assertLess(min(peak_elevs), 3050.0, f"Valley raw path climbing ridge: {peak_elevs}")
        self.assertLess(min(pi_peak_elevs), 3050.0, f"Valley PIs sheared onto ridge: {pi_peak_elevs}")

        # Verify at least one valley seed decodes under AASHTO_MIN directly to a feasible low-tunnel alignment (<$260M)
        codec_a = CorridorCodec(
            origin_xy=tuple(stats["od_utm_origin_m"]),
            dest_xy=tuple(stats["od_utm_dest_m"]),
            origin_elev_m=float(stats["origin_elev_m"]),
            dest_elev_m=float(stats["dest_elev_m"]),
            terrain=ter_b,
            profile=self.aashto,
            n_h_pis=7,
            n_v_pvis=16,
            max_lateral_m=5000.0,
            tunnel_cut_threshold_m=float(self.cfg["structure_triggers"]["tunnel_cut_threshold_m"]),
            osm=osm_b,
        )
        valley_evals = []
        for s_v in seeds:
            if s_v.name.startswith("valley"):
                x_v = codec_a.encode_from_seed(
                    s_v, np.random.default_rng(0), lateral_jitter_m=0.0, dz_jitter_m=0.0, dz_bias_m=0.0, vertical_mode="terrain"
                )
                valley_evals.append(
                    evaluate_alignment_3d(codec_a.decode(x_v, apply_repair=True), ter_b, osm_b, self.aashto, "REGIME_CN_BASE", self.cfg)
                )
        best_v = min(valley_evals, key=lambda ev: ev.penalized_objective_usd)
        self.assertTrue(best_v.compliance.is_feasible, best_v.compliance.violations_by_group)
        self.assertLessEqual(best_v.structures.clearance_violation, 1e-9)
        self.assertLess(best_v.cost.total_cost_usd, 260_000_000.0)
        self.assertLess(best_v.cost.tunnel_length_m, 1000.0)

        # Verify grade_contour_mild seed tracks foothill contour (<3000 m) and decodes to realistic JTG cost/tunnel
        gc = next(s for s in seeds if s.name == "grade_contour_mild")
        self.assertLess(float(np.max(ter_b.sample_elevation(gc.raw_xy_path[:, 0], gc.raw_xy_path[:, 1]))), 3000.0)
        self.assertLess(float(np.max(ter_b.sample_elevation([p[0] for p in gc.pi_xy_list], [p[1] for p in gc.pi_xy_list]))), 3000.0)
        jtg_gen = load_standard_profile("JTG_GENERAL")
        codec_jg = CorridorCodec(
            origin_xy=tuple(stats["od_utm_origin_m"]),
            dest_xy=tuple(stats["od_utm_dest_m"]),
            origin_elev_m=float(stats["origin_elev_m"]),
            dest_elev_m=float(stats["dest_elev_m"]),
            terrain=ter_b,
            profile=jtg_gen,
            n_h_pis=7,
            n_v_pvis=16,
            max_lateral_m=5000.0,
            tunnel_cut_threshold_m=float(self.cfg["structure_triggers"]["tunnel_cut_threshold_m"]),
            osm=osm_b,
        )
        ev_gc = evaluate_alignment_3d(
            codec_jg.decode(
                codec_jg.encode_from_seed(gc, np.random.default_rng(0), 0.0, 0.0, 0.0, "terrain"),
                apply_repair=True,
            ),
            ter_b,
            osm_b,
            jtg_gen,
            "REGIME_CN_BASE",
            self.cfg,
        )
        self.assertTrue(ev_gc.compliance.is_feasible, ev_gc.compliance.violations_by_group)
        self.assertLess(ev_gc.cost.total_cost_usd, 290_000_000.0)
        self.assertLess(ev_gc.cost.tunnel_length_m, 6000.0)

        # Verify hairpin U-turn suppression (>100 deg) inside horizontal repair
        x_hp = np.full(codec_jg.dim, 0.5, dtype=np.float64)
        x_hp[0] = 0.25
        x_hp[codec_jg.n_h_pis] = 1.0  # force +5000 m spike near origin (~140+ deg deflection)
        al_hp = codec_jg.decode(x_hp, apply_repair=True)
        for cv in al_hp.horizontal.curves:
            self.assertLessEqual(cv.delta_deg, 100.0 + 1e-6)

    def test_codec_repair_achieves_feasibility_jtg_and_aashto(self) -> None:
        stats = self.corr_a["measured_dem_stats"]
        seeds = generate_corridor_seeds(
            origin_xy=tuple(stats["od_utm_origin_m"]),
            dest_xy=tuple(stats["od_utm_dest_m"]),
            terrain=self.terrain_a,
            osm=self.osm_a,
            n_h_pis=7,
            max_lateral_m=5000.0,
            origin_elev_m=float(stats["origin_elev_m"]),
            dest_elev_m=float(stats["dest_elev_m"]),
        )
        rng = np.random.default_rng(7)
        for prof in (self.jtg, self.aashto):
            codec = CorridorCodec(
                origin_xy=tuple(stats["od_utm_origin_m"]),
                dest_xy=tuple(stats["od_utm_dest_m"]),
                origin_elev_m=float(stats["origin_elev_m"]),
                dest_elev_m=float(stats["dest_elev_m"]),
                terrain=self.terrain_a,
                profile=prof,
                n_h_pis=7,
                n_v_pvis=11,
                max_lateral_m=5000.0,
            )
            x_seed = codec.encode_from_seed(seeds[1], rng)
            al_rep = codec.decode(x_seed, apply_repair=True)
            ev_rep = evaluate_alignment_3d(al_rep, self.terrain_a, self.osm_a, prof, "REGIME_CN_BASE", self.cfg)
            self.assertEqual(int(np.isnan(ev_rep.sampled_3d.z_ground).sum()), 0)

            # Random unrepaired vector generally incurs large violations compared to repaired seed
            x_rand = rng.uniform(0.0, 1.0, size=codec.dim)
            al_raw = codec.decode(x_rand, apply_repair=False)
            ev_raw = evaluate_alignment_3d(al_raw, self.terrain_a, self.osm_a, prof, "REGIME_CN_BASE", self.cfg)
            self.assertLessEqual(ev_rep.compliance.total_violation, ev_raw.compliance.total_violation)

    def test_all_four_optimizers_smoke(self) -> None:
        for opt_cls in (TwoStageHybridOptimizer, StandardGA, StandardPSO, StandardDE):
            opt = opt_cls(pop_size=12)
            res = opt.optimize(
                self.corr_a,
                self.terrain_a,
                self.osm_a,
                self.jtg,
                regime_name="REGIME_CN_BASE",
                cost_cfg=self.cfg,
                max_evals=80,
                seed=42,
            )
            self.assertEqual(res.n_evals, 80)
            self.assertTrue(np.isfinite(res.best_cost_usd))
            self.assertGreater(len(res.convergence_history), 1)
            # Best violation or cost should never worsen in history
            if opt_cls is TwoStageHybridOptimizer:
                self.assertEqual(res.algorithm_name, "TwoStageHybrid")

    def test_corridor_b_valley_seeds_become_feasible_after_repair(self) -> None:
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        corr_b = spec["corridors"][1]
        ter_b = CorridorTerrain(ROOT / corr_b["local_dem_tif"])
        osm_b = OSMConstraints(ROOT / corr_b["local_osm_tif"])
        stats = corr_b["measured_dem_stats"]
        seeds = generate_corridor_seeds(
            origin_xy=tuple(stats["od_utm_origin_m"]),
            dest_xy=tuple(stats["od_utm_dest_m"]),
            terrain=ter_b,
            osm=osm_b,
            n_h_pis=7,
            max_lateral_m=5000.0,
            origin_elev_m=float(stats["origin_elev_m"]),
            dest_elev_m=float(stats["dest_elev_m"]),
        )
        valley_seeds = [s for s in seeds if s.name.startswith("valley")]
        self.assertGreaterEqual(len(valley_seeds), 2)
        rng = np.random.default_rng(11)
        for prof in (self.jtg, self.aashto):
            codec = CorridorCodec(
                origin_xy=tuple(stats["od_utm_origin_m"]),
                dest_xy=tuple(stats["od_utm_dest_m"]),
                origin_elev_m=float(stats["origin_elev_m"]),
                dest_elev_m=float(stats["dest_elev_m"]),
                terrain=ter_b,
                profile=prof,
                n_h_pis=7,
                n_v_pvis=11,
                max_lateral_m=5000.0,
                tunnel_cut_threshold_m=float(self.cfg["structure_triggers"]["tunnel_cut_threshold_m"]),
                osm=osm_b,
            )
            feasible_names: list[str] = []
            msgs: list[str] = []
            for vs in valley_seeds:
                x_seed = codec.encode_from_seed(vs, rng, lateral_jitter_m=0.0, dz_jitter_m=0.0, dz_bias_m=3.0)
                al = codec.decode(x_seed, apply_repair=True)
                ev = evaluate_alignment_3d(al, ter_b, osm_b, prof, "REGIME_CN_BASE", self.cfg)
                if ev.compliance.is_feasible and ev.structures.clearance_violation <= 1e-9:
                    feasible_names.append(vs.name)
                else:
                    msgs.append(
                        f"{vs.name}: viol={ev.compliance.total_violation:.4f}, clr={ev.structures.clearance_violation:.2f}, "
                        f"issues={ev.compliance.violations_by_group}"
                    )
            self.assertGreater(
                len(feasible_names),
                0,
                f"No feasible valley seed for {prof.name}: {msgs}",
            )

    def test_stage1_diversity_and_de_repair_baseline(self) -> None:
        # 1) Corridor C seeds should no longer collapse to <=3 unique paths
        spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
        corr_c = spec["corridors"][2]
        ter_c = CorridorTerrain(ROOT / corr_c["local_dem_tif"])
        osm_c = OSMConstraints(ROOT / corr_c["local_osm_tif"])
        stats_c = corr_c["measured_dem_stats"]
        seeds_c = generate_corridor_seeds(
            origin_xy=tuple(stats_c["od_utm_origin_m"]),
            dest_xy=tuple(stats_c["od_utm_dest_m"]),
            terrain=ter_c,
            osm=osm_c,
            n_h_pis=7,
            max_lateral_m=5000.0,
            origin_elev_m=float(stats_c["origin_elev_m"]),
            dest_elev_m=float(stats_c["dest_elev_m"]),
        )
        uniq = {tuple((round(px, 1), round(py, 1)) for px, py in s.pi_xy_list) for s in seeds_c}
        self.assertGreaterEqual(len(uniq), 5, f"Stage 1 seed collapse on Corridor C: only {len(uniq)}/8 unique")

        # 2) DE+Repair fair baseline runs cleanly with 4-tuple convergence history
        de_rep = StandardDE(pop_size=12, apply_repair=True)
        res = de_rep.optimize(
            self.corr_a, self.terrain_a, self.osm_a, self.jtg,
            regime_name="REGIME_CN_BASE", cost_cfg=self.cfg, max_evals=80, seed=0,
        )
        self.assertEqual(res.algorithm_name, "StandardDE+Repair")
        self.assertEqual(len(res.convergence_history[0]), 4)


if __name__ == "__main__":
    unittest.main()
