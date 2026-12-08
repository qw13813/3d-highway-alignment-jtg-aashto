"""Unit tests for frozen JTG D20-2017 & AASHTO Green Book 2018 standards engine."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.standards import (
    ALL_GROUPS,
    aashto_min_spiral_length,
    aashto_ssd_grade_adjusted,
    build_ablation_profile,
    check_jtg_table_8_3_5_downhill,
    check_tunnel_grade,
    load_standard_profile,
)


class TestPhase1DataFiles(unittest.TestCase):
    def test_json_configs_valid(self) -> None:
        for rel_path in (
            "data/standards_80kmh.json",
            "data/cost_params/dual_cost_regimes.json",
            "data/corridors/corridors_spec.json",
        ):
            fp = ROOT / rel_path
            self.assertTrue(fp.exists(), f"Missing config file: {fp}")
            with fp.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertIsInstance(data, dict)

    def test_dual_cost_regimes_locked_ratios(self) -> None:
        fp = ROOT / "data/cost_params/dual_cost_regimes.json"
        with fp.open("r", encoding="utf-8") as fh:
            cost_cfg = json.load(fh)

        triggers = cost_cfg["structure_triggers"]
        self.assertAlmostEqual(triggers["high_fill_slope_protection_threshold_m"], 16.0)
        self.assertAlmostEqual(triggers["bridge_fill_threshold_m"], 20.0)
        self.assertAlmostEqual(triggers["high_cut_slope_protection_threshold_m"], 20.0)
        self.assertAlmostEqual(triggers["tunnel_cut_threshold_m"], 30.0)

        cn = cost_cfg["regimes"]["REGIME_CN_BASE"]
        intl = cost_cfg["regimes"]["REGIME_INTL_HIGH_STRUCT"]
        self.assertAlmostEqual(intl["earth_cut_usd_per_m3"], cn["earth_cut_usd_per_m3"])
        self.assertAlmostEqual(intl["bridge_base_usd_per_m"] / cn["bridge_base_usd_per_m"], 1.3)
        self.assertAlmostEqual(
            intl["bridge_pier_slope_usd_per_m_per_m"] / cn["bridge_pier_slope_usd_per_m_per_m"],
            1.3,
        )
        self.assertAlmostEqual(
            intl["tunnel_twin_bore_base_usd_per_m"] / cn["tunnel_twin_bore_base_usd_per_m"],
            1.8,
        )
        self.assertAlmostEqual(
            intl["tunnel_portal_fixed_usd_each"] / cn["tunnel_portal_fixed_usd_each"],
            1.8,
        )


class TestStandardsLoaderAndFormulas(unittest.TestCase):
    def test_profiles_and_locked_thresholds(self) -> None:
        jtg_lim = load_standard_profile("JTG_LIMIT")
        jtg_gen = load_standard_profile("JTG_GENERAL")
        aashto = load_standard_profile("AASHTO_MIN")

        # G1 compact mountainous cross-section
        self.assertAlmostEqual(jtg_lim.group("G1")["subgrade_width_m"], 24.5)
        self.assertAlmostEqual(jtg_gen.group("G1")["subgrade_width_m"], 25.5)
        self.assertAlmostEqual(aashto.group("G1")["subgrade_width_m"], 23.4)

        # G2 horizontal radii & spirals
        self.assertAlmostEqual(jtg_lim.group("G2")["min_radius_m"], 250.0)
        self.assertAlmostEqual(jtg_gen.group("G2")["min_radius_m"], 400.0)
        self.assertAlmostEqual(aashto.group("G2")["min_radius_m"], 229.0)
        self.assertTrue(jtg_lim.group("G2")["spiral_mandatory"])
        self.assertFalse(aashto.group("G2")["spiral_mandatory"])

        # G3 6V/2V tangent length rules
        self.assertAlmostEqual(jtg_lim.group("G3")["min_same_dir_tangent_m"], 480.0)
        self.assertAlmostEqual(jtg_lim.group("G3")["min_reverse_dir_tangent_m"], 160.0)
        self.assertIsNone(aashto.group("G3")["min_same_dir_tangent_m"])

        # G5 crest/sag K values and object height
        self.assertAlmostEqual(jtg_lim.group("G5")["object_height_m"], 0.10)
        self.assertAlmostEqual(aashto.group("G5")["object_height_m"], 0.60)
        self.assertAlmostEqual(jtg_lim.group("G5")["min_crest_K"], 30.0)
        self.assertAlmostEqual(jtg_gen.group("G5")["min_crest_K"], 45.0)
        self.assertAlmostEqual(aashto.group("G5")["min_crest_K"], 26.0)

    def test_ablation_clause_swapping(self) -> None:
        base = load_standard_profile("AASHTO_MIN")
        donor = load_standard_profile("JTG_LIMIT")
        hybrid = build_ablation_profile("AASHTO_MIN", "JTG_LIMIT", ["G5"])

        self.assertEqual(hybrid.group("G5"), donor.group("G5"))
        for grp in ALL_GROUPS:
            if grp != "G5":
                self.assertEqual(hybrid.group(grp), base.group(grp))

    def test_aashto_ssd_grade_adjusted_matches_green_book(self) -> None:
        # Eq. 3-2 / 3-3 metric formula yields 128.3 m at 0%, 135.2 m at -3%, 143.5 m at -6%,
        # 122.5 m at +3%, 117.6 m at +6% (Green Book Table 3-1/3-2 rounded values: 130, 136, 144, 123, 118 m)
        self.assertAlmostEqual(aashto_ssd_grade_adjusted(80.0, 0.0), 128.3, delta=0.2)
        self.assertAlmostEqual(aashto_ssd_grade_adjusted(80.0, -0.03), 135.2, delta=0.2)
        self.assertAlmostEqual(aashto_ssd_grade_adjusted(80.0, -0.06), 143.5, delta=0.2)
        self.assertAlmostEqual(aashto_ssd_grade_adjusted(80.0, 0.03), 122.5, delta=0.2)
        self.assertAlmostEqual(aashto_ssd_grade_adjusted(80.0, 0.06), 117.6, delta=0.2)

    def test_aashto_min_spiral_length(self) -> None:
        # R=229 m at 80 km/h: comfort = 0.0214*80^3/(229*1.2) = 39.87 m; offset = sqrt(4.8*229) = 33.15 m
        ls_229 = aashto_min_spiral_length(229.0, 80.0)
        self.assertAlmostEqual(ls_229, 39.87, delta=0.2)
        # R=500 m: offset = sqrt(4.8*500) = 48.99 m > comfort 18.26 m
        ls_500 = aashto_min_spiral_length(500.0, 80.0)
        self.assertAlmostEqual(ls_500, 48.99, delta=0.1)

    def test_jtg_table_8_3_5_downhill_limits(self) -> None:
        jtg_lim = load_standard_profile("JTG_LIMIT")
        aashto = load_standard_profile("AASHTO_MIN")

        # <2.5% unconstrained
        ok, _ = check_jtg_table_8_3_5_downhill(-2.4, 25.0, 600.0, jtg_lim)
        self.assertTrue(ok)

        # 4.0% allows up to 6.8 km / 270 m
        ok, _ = check_jtg_table_8_3_5_downhill(-4.0, 5.0, 200.0, jtg_lim)
        self.assertTrue(ok)

        # 4.0% with 7.0 km / 280 m fails
        ok, msg = check_jtg_table_8_3_5_downhill(-4.0, 7.0, 280.0, jtg_lim)
        self.assertFalse(ok)
        self.assertIn("Table 8.3.5", msg)

        # AASHTO has no fixed Table 8.3.5 cap
        ok_aashto, _ = check_jtg_table_8_3_5_downhill(-4.0, 7.0, 280.0, aashto)
        self.assertTrue(ok_aashto)

    def test_tunnel_grade_rules(self) -> None:
        jtg_lim = load_standard_profile("JTG_LIMIT")
        aashto = load_standard_profile("AASHTO_MIN")

        # JTG: 80 m short tunnel (<100 m) exempt from 3% cap and 0.3% min -> 3.5% and 0.1% both pass
        ok_short, _ = check_tunnel_grade(3.5, 80.0, jtg_lim)
        self.assertTrue(ok_short)
        ok_short_flat, _ = check_tunnel_grade(0.1, 80.0, jtg_lim)
        self.assertTrue(ok_short_flat)

        # Superelevation runoff at R=250 m under JTG exceeds 70 m
        from src.standards import design_superelevation_pct, min_superelevation_runoff_and_runout_m
        lr_jtg, _ = min_superelevation_runoff_and_runout_m(250.0, jtg_lim)
        self.assertGreater(lr_jtg, 95.0)
        # JTG_GENERAL (min_radius_m=400 m) must anchor e_max=8% at R=250 m, not R=400 m
        jtg_gen = load_standard_profile("JTG_GENERAL")
        e_lim_400 = design_superelevation_pct(400.0, jtg_lim)
        e_gen_400 = design_superelevation_pct(400.0, jtg_gen)
        self.assertAlmostEqual(e_gen_400, e_lim_400, delta=1e-6)
        self.assertLess(e_gen_400, 6.0)
        lr_aas, lt_aas = min_superelevation_runoff_and_runout_m(229.0, aashto)
        self.assertGreater(lr_aas, 80.0)
        self.assertGreater(lt_aas, 20.0)

        # JTG: 500 m tunnel at 3.5% fails standard 3.0% limit, passes with justified exception
        ok_long, _ = check_tunnel_grade(3.5, 500.0, jtg_lim, allow_jtg_exception=False)
        self.assertFalse(ok_long)
        ok_exc, _ = check_tunnel_grade(3.5, 500.0, jtg_lim, allow_jtg_exception=True)
        self.assertTrue(ok_exc)

        # JTG drainage minimum 0.3%
        ok_flat, _ = check_tunnel_grade(0.2, 500.0, jtg_lim)
        self.assertFalse(ok_flat)

        # AASHTO allows roadway max grade (6%) in tunnel
        ok_aashto, _ = check_tunnel_grade(4.5, 500.0, aashto)
        self.assertTrue(ok_aashto)


if __name__ == "__main__":
    unittest.main()
