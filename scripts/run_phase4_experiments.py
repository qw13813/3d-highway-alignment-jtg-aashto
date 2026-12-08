"""Resumable multi-core Phase 4 experimental matrix runner with atomic JSONL checkpoints."""

from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import (
    evaluate_30yr_lcc,
    evaluate_operating_speed_safety,
    load_cost_config,
)
from src.optimizer import (
    StandardDE,
    StandardGA,
    StandardPSO,
    TwoStageHybridOptimizer,
)
from src.standards import StandardProfile, build_ablation_profile, load_standard_profile
from src.terrain import CorridorTerrain, OSMConstraints

PHASE4_DIR = ROOT / "experiments" / "phase4"

STAGE_FILES: dict[str, Path] = {
    "bench": PHASE4_DIR / "exp3_algo_benchmark.jsonl",
    "osm_off": PHASE4_DIR / "exp4_osm_off_ablation.jsonl",
    "main": PHASE4_DIR / "exp1_main_matrix.jsonl",
    "ablation": PHASE4_DIR / "exp2_clause_ablation.jsonl",
    "sensitivity": PHASE4_DIR / "exp5_sensitivity.jsonl",
}

_WORKER_SPEC: dict[str, Any] | None = None
_WORKER_COST_CFG: dict[str, Any] | None = None
_WORKER_CACHE: dict[tuple[int, bool], tuple[dict[str, Any], CorridorTerrain, OSMConstraints | None]] = {}


@dataclass(frozen=True)
class Phase4Task:
    task_key: str
    stage: str
    corridor_idx: int
    profile_spec: str  # "JTG_LIMIT", "AASHTO_MIN", "JTG_GENERAL", or "ABLATION:G4+G6"
    regime_name: str
    algorithm_name: str
    seed: int
    use_osm: bool
    sensitivity_tag: str  # "base", "struct_minus30", "struct_plus30", "earth_minus30", "earth_plus30", "alpine_emax6"
    max_evals: int
    pop_size: int = 44
    include_history: bool = False


def _get_corridor_assets(corridor_idx: int, use_osm: bool) -> tuple[dict[str, Any], CorridorTerrain, OSMConstraints | None]:
    global _WORKER_SPEC
    if _WORKER_SPEC is None:
        _WORKER_SPEC = json.loads((ROOT / "data" / "corridors" / "corridors_spec.json").read_text(encoding="utf-8"))
    key = (corridor_idx, use_osm)
    cached = _WORKER_CACHE.get(key)
    if cached is not None:
        return cached
    corr = _WORKER_SPEC["corridors"][corridor_idx]
    ter = CorridorTerrain(ROOT / corr["local_dem_tif"])
    osm = OSMConstraints(ROOT / corr["local_osm_tif"]) if use_osm else None
    _WORKER_CACHE[key] = (corr, ter, osm)
    return corr, ter, osm


def _build_profile_for_task(profile_spec: str, sensitivity_tag: str) -> StandardProfile:
    if profile_spec.startswith("ABLATION:"):
        swap_str = profile_spec.split(":", 1)[1]
        swap_groups = [g for g in swap_str.split("+") if g]
        prof = build_ablation_profile("AASHTO_MIN", "JTG_LIMIT", swap_groups)
        return prof

    prof = load_standard_profile(profile_spec)
    if sensitivity_tag == "alpine_emax6":
        new_groups = copy.deepcopy(prof.groups)
        new_meta = copy.deepcopy(prof.metadata)
        new_meta["e_max_pct"] = 6.0
        r_6 = 270.0 if "JTG" in profile_spec else 252.0
        new_groups["G2"]["e_max_pct"] = 6.0
        new_groups["G2"]["e_max_radius_m"] = r_6
        new_groups["G2"]["min_radius_m"] = r_6
        return StandardProfile(
            name=f"{prof.name}_EMAX6",
            label=f"{prof.label} (Alpine e_max=6%)",
            standard_family=prof.standard_family,
            groups=new_groups,
            metadata=new_meta,
        )
    return prof


def _build_cost_cfg_for_task(regime_name: str, sensitivity_tag: str) -> dict[str, Any]:
    global _WORKER_COST_CFG
    if _WORKER_COST_CFG is None:
        _WORKER_COST_CFG = load_cost_config()
    if sensitivity_tag in ("base", "alpine_emax6"):
        return _WORKER_COST_CFG

    cfg = copy.deepcopy(_WORKER_COST_CFG)
    reg = cfg["regimes"][regime_name]
    if sensitivity_tag in ("struct_minus30", "struct_plus30"):
        factor = 0.70 if sensitivity_tag == "struct_minus30" else 1.30
        for key in (
            "bridge_base_usd_per_m",
            "bridge_pier_slope_usd_per_m_per_m",
            "tunnel_twin_bore_base_usd_per_m",
            "tunnel_portal_fixed_usd_each",
            "retaining_wall_usd_per_m2_face",
        ):
            reg[key] = float(reg[key]) * factor
    elif sensitivity_tag in ("earth_minus30", "earth_plus30"):
        factor = 0.70 if sensitivity_tag == "earth_minus30" else 1.30
        for key in (
            "earth_cut_usd_per_m3",
            "rock_cut_usd_per_m3",
            "fill_compaction_usd_per_m3",
            "haul_incremental_usd_per_m3_km",
            "spoil_or_borrow_usd_per_m3",
            "slope_protection_usd_per_m2",
        ):
            reg[key] = float(reg[key]) * factor
    return cfg


def _max_window_turn_deg(xs: np.ndarray, ys: np.ndarray, window_steps: int = 75) -> float:
    if len(xs) <= window_steps + 1:
        return 0.0
    hdgs = np.arctan2(np.diff(ys), np.diff(xs))
    dhdg = np.unwrap(hdgs)
    if len(dhdg) <= window_steps:
        return 0.0
    return float(np.max(np.abs(dhdg[window_steps:] - dhdg[:-window_steps])) * (180.0 / math.pi))


def _run_one_task(task: Phase4Task) -> dict[str, Any]:
    corr, ter, osm = _get_corridor_assets(task.corridor_idx, task.use_osm)
    prof = _build_profile_for_task(task.profile_spec, task.sensitivity_tag)
    eff_cfg = _build_cost_cfg_for_task(task.regime_name, task.sensitivity_tag)

    alg = task.algorithm_name
    if alg == "TwoStageHybrid":
        res = TwoStageHybridOptimizer(pop_size=task.pop_size).optimize(
            corr, ter, osm, prof, task.regime_name, eff_cfg,
            max_evals=task.max_evals, seed=task.seed, use_stage1=True, use_polish=True,
        )
    elif alg == "JADE+Repair(NoStage1)":
        res = TwoStageHybridOptimizer(pop_size=task.pop_size).optimize(
            corr, ter, osm, prof, task.regime_name, eff_cfg,
            max_evals=task.max_evals, seed=task.seed, use_stage1=False, use_polish=True,
        )
    elif alg == "DE+Repair":
        res = StandardDE(pop_size=task.pop_size, apply_repair=True).optimize(
            corr, ter, osm, prof, task.regime_name, eff_cfg,
            max_evals=task.max_evals, seed=task.seed,
        )
    elif alg == "GA+Repair":
        res = StandardGA(pop_size=task.pop_size, apply_repair=True).optimize(
            corr, ter, osm, prof, task.regime_name, eff_cfg,
            max_evals=task.max_evals, seed=task.seed,
        )
    elif alg == "PSO+Repair":
        res = StandardPSO(pop_size=task.pop_size, apply_repair=True).optimize(
            corr, ter, osm, prof, task.regime_name, eff_cfg,
            max_evals=task.max_evals, seed=task.seed,
        )
    elif alg == "StandardDE":
        res = StandardDE(pop_size=task.pop_size, apply_repair=False).optimize(
            corr, ter, osm, prof, task.regime_name, eff_cfg,
            max_evals=task.max_evals, seed=task.seed,
        )
    else:
        raise ValueError(f"Unknown algorithm: {alg}")

    ev = res.best_eval
    c = ev.cost
    st = ev.structures
    ew = ev.earthwork
    samp = ev.sampled_3d
    saf = evaluate_operating_speed_safety(res.best_alignment, samp, design_speed_kmh=80.0)

    lcc_by_aadt: dict[str, dict[str, float]] = {}
    for label_a, aadt_val in (("lcc_10k", 10_000.0), ("lcc_20k", 20_000.0), ("lcc_35k", 35_000.0)):
        lcc = evaluate_30yr_lcc(
            c, st, samp, safety=saf, regime_name=task.regime_name, aadt=aadt_val, cost_cfg=eff_cfg
        )
        lcc_by_aadt[label_a] = {
            "om_pv_musd": round(lcc.om_30yr_pv_usd / 1e6, 3),
            "agency_musd": round(lcc.agency_lcc_30yr_usd / 1e6, 3),
            "user_pv_musd": round(lcc.user_cost_30yr_pv_usd / 1e6, 3),
            "social_musd": round(lcc.total_social_lcc_30yr_usd / 1e6, 3),
        }

    record: dict[str, Any] = {
        "task_key": task.task_key,
        "stage": task.stage,
        "corridor_idx": task.corridor_idx,
        "corridor_id": corr["id"],
        "profile_name": task.profile_spec,
        "regime_name": task.regime_name,
        "algorithm_name": task.algorithm_name,
        "seed": task.seed,
        "use_osm": task.use_osm,
        "sensitivity_tag": task.sensitivity_tag,
        "max_evals": task.max_evals,
        "is_feasible": bool(res.is_feasible),
        "violation": round(float(res.best_violation), 6),
        "violations_by_group": ev.compliance.violations_by_group,
        "runtime_s": round(float(res.runtime_s), 2),
        # Costs (M USD)
        "total_cost_musd": round(c.total_cost_usd / 1e6, 3),
        "cost_per_km_musd": round(c.cost_per_km_usd / 1e6, 3),
        "earthwork_musd": round(c.earthwork_cost_usd / 1e6, 3),
        "haul_musd": round(c.haul_cost_usd / 1e6, 3),
        "slope_prot_musd": round(c.slope_protection_cost_usd / 1e6, 3),
        "bridge_musd": round(c.bridge_cost_usd / 1e6, 3),
        "tunnel_musd": round(c.tunnel_cost_usd / 1e6, 3),
        "crossing_musd": round(c.crossing_surcharge_usd / 1e6, 3),
        "pavement_musd": round(c.pavement_cost_usd / 1e6, 3),
        "row_env_musd": round(c.row_env_cost_usd / 1e6, 3),
        # Geometry & Structures
        "total_length_km": round(c.total_length_m / 1000.0, 3),
        "bridge_length_km": round(c.bridge_length_m / 1000.0, 3),
        "tunnel_length_km": round(c.tunnel_length_m / 1000.0, 3),
        "subgrade_length_km": round(st.subgrade_length_m / 1000.0, 3),
        "btr_pct": round(c.bridge_tunnel_ratio_pct, 2),
        "n_bridges": len(st.bridges),
        "n_tunnels": len(st.tunnels),
        "cut_mm3": round(c.cut_volume_m3 / 1e6, 3),
        "fill_mm3": round(c.fill_volume_m3 / 1e6, 3),
        "net_imbalance_mm3": round(c.net_imbalance_m3 / 1e6, 3),
        "high_fill_km": round(ew.high_fill_length_m / 1000.0, 3),
        "high_cut_km": round(ew.high_cut_length_m / 1000.0, 3),
        "max_turn_deg": round(_max_window_turn_deg(samp.x, samp.y), 2),
        # 3D Safety
        "min_v85_kmh": round(saf.min_v85_kmh, 2),
        "mean_v85_kmh": round(saf.mean_v85_kmh, 2),
        "min_truck_v85_kmh": round(saf.min_truck_v85_kmh, 2),
        "max_truck_speed_drop_kmh": round(saf.max_truck_speed_drop_kmh, 2),
        "max_car_truck_speed_diff_kmh": round(saf.max_car_truck_speed_diff_kmh, 2),
        "truck_diff_tier": saf.truck_diff_tier,
        "lamm_crit1_max_diff_kmh": round(saf.lamm_crit1_max_diff_kmh, 2),
        "lamm_crit2_max_delta_v85_kmh": round(saf.lamm_crit2_max_delta_v85_kmh, 2),
        "overall_lamm_tier": saf.overall_lamm_tier,
        "overall_safety_tier": saf.overall_safety_tier,
        "ccr_gon_per_km": round(saf.ccr_gon_per_km, 2),
        "min_radius_used_m": round(saf.min_radius_used_m, 1) if np.isfinite(saf.min_radius_used_m) else None,
        "pct_steep_grade_gt3": round(saf.pct_steep_grade_gt3, 2),
        # 30-yr LCC across AADT tiers
        "lcc_10k": lcc_by_aadt["lcc_10k"],
        "lcc_20k": lcc_by_aadt["lcc_20k"],
        "lcc_35k": lcc_by_aadt["lcc_35k"],
        # Reproducibility vector
        "best_x": [round(float(v), 6) for v in res.best_x],
    }
    if task.include_history:
        record["history"] = [
            [int(nfe), round(c_usd / 1e6, 3), round(p_usd / 1e6, 3), round(viol, 6)]
            for (nfe, c_usd, p_usd, viol) in res.convergence_history
        ]
    return record


def build_stage_tasks(stage: str, max_seeds_override: int | None = None) -> list[Phase4Task]:
    tasks: list[Phase4Task] = []
    if stage == "bench":
        n_seeds = min(15, max_seeds_override) if max_seeds_override is not None else 15
        algos = [
            "TwoStageHybrid",
            "JADE+Repair(NoStage1)",
            "DE+Repair",
            "GA+Repair",
            "PSO+Repair",
            "StandardDE",
        ]
        for seed in range(n_seeds):
            for alg in algos:
                tk = f"bench|B|JTG_LIMIT|REGIME_CN_BASE|{alg}|s{seed}"
                tasks.append(
                    Phase4Task(
                        task_key=tk,
                        stage="bench",
                        corridor_idx=1,
                        profile_spec="JTG_LIMIT",
                        regime_name="REGIME_CN_BASE",
                        algorithm_name=alg,
                        seed=seed,
                        use_osm=True,
                        sensitivity_tag="base",
                        max_evals=1500,
                        include_history=True,
                    )
                )
    elif stage == "osm_off":
        n_seeds = min(10, max_seeds_override) if max_seeds_override is not None else 10
        for cidx in (0, 1, 2):
            for prof in ("JTG_LIMIT", "AASHTO_MIN"):
                for seed in range(n_seeds):
                    tk = f"osm_off|C{cidx}|{prof}|REGIME_CN_BASE|s{seed}"
                    tasks.append(
                        Phase4Task(
                            task_key=tk,
                            stage="osm_off",
                            corridor_idx=cidx,
                            profile_spec=prof,
                            regime_name="REGIME_CN_BASE",
                            algorithm_name="TwoStageHybrid",
                            seed=seed,
                            use_osm=False,
                            sensitivity_tag="base",
                            max_evals=3500,
                        )
                    )
    elif stage == "main":
        n_seeds = min(15, max_seeds_override) if max_seeds_override is not None else 15
        for cidx in (0, 1, 2):
            for reg in ("REGIME_CN_BASE", "REGIME_INTL_HIGH_STRUCT"):
                for prof in ("JTG_LIMIT", "AASHTO_MIN", "JTG_GENERAL"):
                    for seed in range(n_seeds):
                        tk = f"main|C{cidx}|{prof}|{reg}|s{seed}"
                        tasks.append(
                            Phase4Task(
                                task_key=tk,
                                stage="main",
                                corridor_idx=cidx,
                                profile_spec=prof,
                                regime_name=reg,
                                algorithm_name="TwoStageHybrid",
                                seed=seed,
                                use_osm=True,
                                sensitivity_tag="base",
                                max_evals=3500,
                            )
                        )
    elif stage == "ablation":
        n_seeds = min(10, max_seeds_override) if max_seeds_override is not None else 10
        swaps = ["G1", "G2", "G3", "G4", "G5", "G6", "G4+G6"]
        for cidx in (1, 2):
            for sw in swaps:
                pspec = f"ABLATION:{sw}"
                for seed in range(n_seeds):
                    tk = f"ablation|C{cidx}|{pspec}|REGIME_CN_BASE|s{seed}"
                    tasks.append(
                        Phase4Task(
                            task_key=tk,
                            stage="ablation",
                            corridor_idx=cidx,
                            profile_spec=pspec,
                            regime_name="REGIME_CN_BASE",
                            algorithm_name="TwoStageHybrid",
                            seed=seed,
                            use_osm=True,
                            sensitivity_tag="base",
                            max_evals=3500,
                        )
                    )
    elif stage == "sensitivity":
        n_seeds = min(5, max_seeds_override) if max_seeds_override is not None else 5
        for cidx in (1, 2):
            for tag in ("struct_minus30", "struct_plus30", "earth_minus30", "earth_plus30"):
                for prof in ("JTG_LIMIT", "AASHTO_MIN"):
                    for seed in range(n_seeds):
                        tk = f"sensitivity|C{cidx}|{prof}|{tag}|s{seed}"
                        tasks.append(
                            Phase4Task(
                                task_key=tk,
                                stage="sensitivity",
                                corridor_idx=cidx,
                                profile_spec=prof,
                                regime_name="REGIME_CN_BASE",
                                algorithm_name="TwoStageHybrid",
                                seed=seed,
                                use_osm=True,
                                sensitivity_tag=tag,
                                max_evals=3500,
                            )
                        )
        # Alpine e_max=6% check on Corridor B (elev. 2,490-3,774 m snow/ice tier)
        for prof in ("JTG_LIMIT", "AASHTO_MIN"):
            for seed in range(n_seeds):
                tk = f"sensitivity|C1|{prof}|alpine_emax6|s{seed}"
                tasks.append(
                    Phase4Task(
                        task_key=tk,
                        stage="sensitivity",
                        corridor_idx=1,
                        profile_spec=prof,
                        regime_name="REGIME_CN_BASE",
                        algorithm_name="TwoStageHybrid",
                        seed=seed,
                        use_osm=True,
                        sensitivity_tag="alpine_emax6",
                        max_evals=3500,
                    )
                )
    else:
        raise ValueError(f"Unknown stage: {stage}")
    return tasks


def _load_completed_keys(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
                if "task_key" in row:
                    done.add(str(row["task_key"]))
            except json.JSONDecodeError:
                continue
    return done


def run_stage(stage: str, workers: int, max_seeds_override: int | None) -> None:
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STAGE_FILES[stage]
    all_tasks = build_stage_tasks(stage, max_seeds_override=max_seeds_override)
    done_keys = _load_completed_keys(out_path)
    pending = [t for t in all_tasks if t.task_key not in done_keys]

    print(
        f"\n=== Phase 4 Stage [{stage}] -> {out_path.name} | "
        f"total={len(all_tasks)} | already_done={len(done_keys)} | pending={len(pending)} | workers={workers} ===",
        flush=True,
    )
    if not pending:
        print(f"  Stage [{stage}] already complete.", flush=True)
        return

    t0 = time.perf_counter()
    completed = 0
    feas_ok = 0
    with out_path.open("a", encoding="utf-8") as fh:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_run_one_task, task): task for task in pending}
            for fut in as_completed(fut_map):
                rec = fut.result()
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                completed += 1
                if rec["is_feasible"]:
                    feas_ok += 1
                if completed % 10 == 0 or completed == len(pending):
                    elapsed = time.perf_counter() - t0
                    rate = elapsed / completed
                    eta = rate * (len(pending) - completed)
                    print(
                        f"  [{stage}] {completed:3d}/{len(pending)} ({elapsed:6.1f}s, ETA {eta:6.1f}s) | "
                        f"last: {rec['corridor_id']} {rec['profile_name']} {rec['algorithm_name']} s={rec['seed']} "
                        f"feas={rec['is_feasible']} cost=${rec['total_cost_musd']:.1f}M "
                        f"trk={rec['truck_diff_tier']}({rec['max_truck_speed_drop_kmh']:.1f}) | "
                        f"batch_feas={feas_ok}/{completed}",
                        flush=True,
                    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable multi-core Phase 4 experimental matrix runner.")
    parser.add_argument(
        "--stage",
        choices=["all", "bench", "osm_off", "main", "ablation", "sensitivity"],
        default="all",
        help="Experiment stage to run (default: all).",
    )
    parser.add_argument("--workers", type=int, default=14, help="Parallel worker count (default: 14).")
    parser.add_argument(
        "--max-seeds-override",
        type=int,
        default=None,
        help="Optional cap on seed count per cell (e.g. 1 for fast smoke check).",
    )
    args = parser.parse_args(argv)

    stages = ["bench", "osm_off", "main", "ablation", "sensitivity"] if args.stage == "all" else [args.stage]
    t_all = time.perf_counter()
    for st in stages:
        run_stage(st, workers=max(1, args.workers), max_seeds_override=args.max_seeds_override)
    print(f"\nPhase 4 runner finished in {time.perf_counter() - t_all:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
