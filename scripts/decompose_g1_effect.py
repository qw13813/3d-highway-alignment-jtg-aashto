"""Reproducible fixed-alignment vs. re-optimization decomposition of the G1 Cross-Section effect."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import evaluate_alignment_3d, load_cost_config
from src.optimizer.encoding import CorridorCodec
from src.standards import build_ablation_profile, load_standard_profile
from src.terrain import CorridorTerrain, OSMConstraints

PHASE4_DIR = ROOT / "experiments" / "phase4"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _comp_dict(ev: Any) -> dict[str, float]:
    c = ev.cost
    return {
        "total": c.total_cost_usd / 1e6,
        "earthwork": c.earthwork_cost_usd / 1e6,
        "haul": c.haul_cost_usd / 1e6,
        "slope_protection": c.slope_protection_cost_usd / 1e6,
        "bridge": c.bridge_cost_usd / 1e6,
        "tunnel": c.tunnel_cost_usd / 1e6,
        "crossing": c.crossing_surcharge_usd / 1e6,
        "pavement": c.pavement_cost_usd / 1e6,
        "row_env": c.row_env_cost_usd / 1e6,
        "bridge_km": c.bridge_length_m / 1000.0,
        "tunnel_km": c.tunnel_length_m / 1000.0,
        "struct_km": (c.bridge_length_m + c.tunnel_length_m) / 1000.0,
        "btr_pct": c.bridge_tunnel_ratio_pct,
    }


def main() -> int:
    spec = json.loads((ROOT / "data" / "corridors" / "corridors_spec.json").read_text(encoding="utf-8"))
    cfg = load_cost_config()
    tun_thresh = float(cfg["structure_triggers"]["tunnel_cut_threshold_m"])
    br_thresh = float(cfg["structure_triggers"]["bridge_fill_threshold_m"])

    exp1 = _load_jsonl(PHASE4_DIR / "exp1_main_matrix.jsonl")
    exp2 = _load_jsonl(PHASE4_DIR / "exp2_clause_ablation.jsonl")

    aashto_prof = load_standard_profile("AASHTO_MIN")
    g1_prof = build_ablation_profile("AASHTO_MIN", "JTG_LIMIT", ["G1"])

    out: dict[str, Any] = {}
    for cidx in (1, 2):
        corr = spec["corridors"][cidx]
        ter = CorridorTerrain(ROOT / corr["local_dem_tif"])
        osm = OSMConstraints(ROOT / corr["local_osm_tif"])
        stats = corr["measured_dem_stats"]
        origin_xy = tuple(stats["od_utm_origin_m"])
        dest_xy = tuple(stats["od_utm_dest_m"])
        origin_z = float(stats["origin_elev_m"])
        dest_z = float(stats["dest_elev_m"])

        codec_aashto = CorridorCodec(
            origin_xy=origin_xy,
            dest_xy=dest_xy,
            origin_elev_m=origin_z,
            dest_elev_m=dest_z,
            terrain=ter,
            profile=aashto_prof,
            n_h_pis=7,
            n_v_pvis=16,
            max_lateral_m=5000.0,
            tunnel_cut_threshold_m=tun_thresh,
            bridge_fill_threshold_m=br_thresh,
            osm=osm,
        )
        codec_g1 = CorridorCodec(
            origin_xy=origin_xy,
            dest_xy=dest_xy,
            origin_elev_m=origin_z,
            dest_elev_m=dest_z,
            terrain=ter,
            profile=g1_prof,
            n_h_pis=7,
            n_v_pvis=16,
            max_lateral_m=5000.0,
            tunnel_cut_threshold_m=tun_thresh,
            bridge_fill_threshold_m=br_thresh,
            osm=osm,
        )

        aas_rows = {
            r["seed"]: r for r in exp1
            if r["corridor_idx"] == cidx and r["regime_name"] == "REGIME_CN_BASE"
            and r["profile_name"] == "AASHTO_MIN" and r["seed"] < 10 and r["is_feasible"]
        }
        g1_rows = {
            r["seed"]: r for r in exp2
            if r["corridor_idx"] == cidx and r["profile_name"] == "ABLATION:G1"
            and r["seed"] < 10 and r["is_feasible"]
        }

        aas_logged_tot, fixed_g1_tot, reopt_logged_tot = [], [], []
        aas_struct_km, reopt_struct_km = [], []
        paired_direct_diffs = []
        direct_comp_diffs: dict[str, list[float]] = {k: [] for k in ("total", "earthwork", "haul", "slope_protection", "bridge", "tunnel", "pavement", "row_env")}

        for s in range(10):
            ra = aas_rows[s]
            rg = g1_rows[s]
            x_a = np.asarray(ra["best_x"], dtype=np.float64)
            # Decode exact AASHTO alignment (unchanged geometry) and re-cost under G1 profile
            al_a = codec_aashto.decode(x_a, apply_repair=True)
            ev_a_check = evaluate_alignment_3d(al_a, ter, osm, aashto_prof, regime_name="REGIME_CN_BASE", cost_cfg=cfg, ds=20.0)
            ev_a_g1 = evaluate_alignment_3d(al_a, ter, osm, g1_prof, regime_name="REGIME_CN_BASE", cost_cfg=cfg, ds=20.0)

            comp_a = _comp_dict(ev_a_check)
            comp_f = _comp_dict(ev_a_g1)

            aas_logged_tot.append(float(ra["total_cost_musd"]))
            fixed_g1_tot.append(comp_f["total"])
            reopt_logged_tot.append(float(rg["total_cost_musd"]))

            aas_struct_km.append(float(ra["bridge_length_km"] + ra["tunnel_length_km"]))
            reopt_struct_km.append(float(rg["bridge_length_km"] + rg["tunnel_length_km"]))
            paired_direct_diffs.append(comp_f["total"] - comp_a["total"])
            for k in direct_comp_diffs:
                direct_comp_diffs[k].append(comp_f[k] - comp_a[k])

        med_aas = float(np.median(aas_logged_tot))
        med_fix = float(np.median(fixed_g1_tot))
        med_reopt = float(np.median(reopt_logged_tot))
        direct_diff_med = med_fix - med_aas
        indirect_diff_med = med_reopt - med_fix
        total_diff_med = med_reopt - med_aas

        med_aas_skm = float(np.median(aas_struct_km))
        med_reopt_skm = float(np.median(reopt_struct_km))
        paired_skm_diffs = [a - b for a, b in zip(reopt_struct_km, aas_struct_km)]

        out[f"C{cidx}"] = {
            "corridor_idx": cidx,
            "n_seeds": 10,
            "medians_musd": {
                "aashto_min": round(med_aas, 3),
                "fixed_alignment_plus_g1": round(med_fix, 3),
                "reoptimized_plus_g1": round(med_reopt, 3),
            },
            "difference_of_medians_musd": {
                "direct_fixed_alignment": round(direct_diff_med, 3),
                "indirect_reoptimization": round(indirect_diff_med, 3),
                "total_plus_g1": round(total_diff_med, 3),
            },
            "paired_median_direct_musd": round(float(np.median(paired_direct_diffs)), 3),
            "direct_component_median_deltas_musd": {
                k: round(float(np.median(v)), 3) for k, v in direct_comp_diffs.items()
            },
            "structure_length_km": {
                "aashto_median": round(med_aas_skm, 3),
                "reopt_g1_median": round(med_reopt_skm, 3),
                "median_diff_km": round(med_reopt_skm - med_aas_skm, 3),
                "mean_diff_km": round(float(np.mean(paired_skm_diffs)), 3),
                "paired_median_diff_km": round(float(np.median(paired_skm_diffs)), 3),
            },
        }
        print(
            f"C{cidx} (+G1): AASHTO={med_aas:.2f} -> FixedG1={med_fix:.2f} -> ReoptG1={med_reopt:.2f} | "
            f"DiffOfMed: direct={direct_diff_med:+.2f}M + indirect={indirect_diff_med:+.2f}M = total={total_diff_med:+.2f}M | "
            f"StructLen diff: med={med_reopt_skm - med_aas_skm:+.2f}km (paired_med={float(np.median(paired_skm_diffs)):+.2f}km)",
            flush=True,
        )

    out_path = PHASE4_DIR / "phase4_g1_decomposition.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved G1 decomposition -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
