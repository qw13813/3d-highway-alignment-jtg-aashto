"""Stage 2: Feasibility-preserving JADE-style hybrid 3D optimizer + local polish."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from src.cost_model import AlignmentEvaluation, evaluate_alignment_3d, load_cost_config
from src.geometry import Alignment3D
from src.standards.spec_loader import StandardProfile
from src.terrain import CorridorTerrain, OSMConstraints

from .encoding import CorridorCodec
from .stage1_corridor import generate_corridor_seeds


@dataclass(frozen=True)
class OptimizationResult:
    """Standardized optimization output across all solvers for Phase 3/4 experiments."""

    algorithm_name: str
    profile_name: str
    regime_name: str
    corridor_id: str
    seed: int
    best_alignment: Alignment3D
    best_eval: AlignmentEvaluation
    best_x: np.ndarray
    is_feasible: bool
    best_cost_usd: float
    best_violation: float
    convergence_history: list[tuple[int, float, float, float]]  # (nfe, cost_usd, penalized_usd, violation)
    n_evals: int
    runtime_s: float


def total_violation(ev: AlignmentEvaluation) -> float:
    """Combined dimensionless standard + hydrological clearance violation."""
    return float(ev.compliance.total_violation + ev.structures.clearance_violation)


def is_fully_feasible(ev: AlignmentEvaluation) -> bool:
    """True iff G2-G6 compliance and bridge hydrological/crossing clearances are all satisfied."""
    return bool(ev.compliance.is_feasible and ev.structures.clearance_violation <= 1e-9)


def is_better(ev_a: AlignmentEvaluation, ev_b: AlignmentEvaluation) -> bool:
    """Deb's feasibility-first comparison rule."""
    feas_a = is_fully_feasible(ev_a)
    feas_b = is_fully_feasible(ev_b)
    if feas_a and not feas_b:
        return True
    if feas_b and not feas_a:
        return False
    if feas_a and feas_b:
        return ev_a.cost.total_cost_usd < ev_b.cost.total_cost_usd

    va = total_violation(ev_a)
    vb = total_violation(ev_b)
    if abs(va - vb) > 1e-9:
        return va < vb
    return ev_a.cost.total_cost_usd < ev_b.cost.total_cost_usd


class TwoStageHybridOptimizer:
    """Stage 1 DEM+OSM multi-corridor seeding + Stage 2 adaptive JADE/repair + local polish."""

    name = "TwoStageHybrid"

    def __init__(
        self,
        pop_size: int = 44,
        n_h_pis: int = 7,
        n_v_pvis: int = 16,
        max_lateral_m: float = 5000.0,
        ds: float = 20.0,
    ) -> None:
        self.pop_size = pop_size
        self.n_h_pis = n_h_pis
        self.n_v_pvis = n_v_pvis
        self.max_lateral_m = max_lateral_m
        self.ds = ds

    def optimize(
        self,
        corridor: dict[str, Any],
        terrain: CorridorTerrain,
        osm: OSMConstraints | None,
        profile: StandardProfile,
        regime_name: str = "REGIME_CN_BASE",
        cost_cfg: dict[str, Any] | None = None,
        max_evals: int = 2000,
        seed: int = 0,
        use_recoverable_foreslope: bool = False,
        soil_depth_scale: float = 1.0,
        use_stage1: bool = True,
        use_polish: bool = True,
    ) -> OptimizationResult:
        t_start = time.perf_counter()
        rng = np.random.default_rng(seed)
        cfg = cost_cfg if cost_cfg is not None else load_cost_config()

        stats = corridor["measured_dem_stats"]
        origin_xy = tuple(stats["od_utm_origin_m"])
        dest_xy = tuple(stats["od_utm_dest_m"])
        origin_z = float(stats["origin_elev_m"])
        dest_z = float(stats["dest_elev_m"])

        codec = CorridorCodec(
            origin_xy=origin_xy,
            dest_xy=dest_xy,
            origin_elev_m=origin_z,
            dest_elev_m=dest_z,
            terrain=terrain,
            profile=profile,
            n_h_pis=self.n_h_pis,
            n_v_pvis=self.n_v_pvis,
            max_lateral_m=self.max_lateral_m,
            tunnel_cut_threshold_m=float(cfg["structure_triggers"]["tunnel_cut_threshold_m"]),
            bridge_fill_threshold_m=float(cfg["structure_triggers"]["bridge_fill_threshold_m"]),
            osm=osm,
        )

        pop_n = min(self.pop_size, max(8, max_evals // 3))
        dim = codec.dim
        pop_x = np.empty((pop_n, dim), dtype=np.float64)
        if use_stage1:
            seeds = generate_corridor_seeds(
                origin_xy=origin_xy,
                dest_xy=dest_xy,
                terrain=terrain,
                osm=osm,
                n_h_pis=self.n_h_pis,
                max_lateral_m=self.max_lateral_m,
                origin_elev_m=origin_z,
                dest_elev_m=dest_z,
            )
            n_seeds = max(1, len(seeds))
            n_seeded = min(pop_n, max(len(seeds), min(4 * len(seeds), int(0.75 * pop_n))))
            slot_specs = (
                ("chord", 0.0, 0.0, 2.0),
                ("terrain", -8.0, 150.0, 8.0),
                ("terrain", 0.0, 180.0, 8.0),
                ("chord", -20.0, 220.0, 10.0),
            )
            for i in range(pop_n):
                if i < n_seeded:
                    slot = (i // n_seeds) % len(slot_specs)
                    v_mode, dz_b, lat_j, dz_j = slot_specs[slot]
                    pop_x[i] = codec.encode_from_seed(
                        seeds[i % n_seeds],
                        rng,
                        lateral_jitter_m=lat_j,
                        dz_jitter_m=dz_j,
                        dz_bias_m=dz_b,
                        vertical_mode=v_mode,
                    )
                else:
                    pop_x[i] = rng.uniform(0.0, 1.0, size=dim)
        else:
            pop_x = rng.uniform(0.0, 1.0, size=(pop_n, dim))

        def _eval_vec(vec: np.ndarray) -> tuple[Alignment3D, AlignmentEvaluation]:
            al = codec.decode(vec, apply_repair=True)
            ev = evaluate_alignment_3d(
                al,
                terrain,
                osm,
                profile,
                regime_name=regime_name,
                cost_cfg=cfg,
                ds=self.ds,
                use_recoverable_foreslope=use_recoverable_foreslope,
                soil_depth_scale=soil_depth_scale,
            )
            return al, ev

        pop_al: list[Alignment3D] = []
        pop_ev: list[AlignmentEvaluation] = []
        n_evals = 0
        history: list[tuple[int, float, float, float]] = []

        best_idx = 0
        for i in range(pop_n):
            al, ev = _eval_vec(pop_x[i])
            pop_al.append(al)
            pop_ev.append(ev)
            n_evals += 1
            if i > 0 and is_better(ev, pop_ev[best_idx]):
                best_idx = i

        best_x = pop_x[best_idx].copy()
        best_al = pop_al[best_idx]
        best_ev = pop_ev[best_idx]
        history.append((n_evals, best_ev.cost.total_cost_usd, best_ev.penalized_objective_usd, total_violation(best_ev)))

        # Stage 2A: Block-aware adaptive JADE (decaying p_top, Cauchy F + Lehmer mean, H/V/Joint crossover)
        de_budget = max(n_evals, int(0.88 * max_evals)) if use_polish else max_evals
        mu_f = 0.45
        mu_cr = 0.35
        archive: list[np.ndarray] = []
        nh = self.n_h_pis
        nv = self.n_v_pvis
        h_dim = 4 * nh
        v_dim = dim - h_dim
        polish_indices = list(range(3 * nh)) + list(range(h_dim, h_dim + 2 * nv))

        def _run_coordinate_polish(budget_cap: int, init_step: float, min_step: float) -> None:
            nonlocal best_x, best_al, best_ev, n_evals
            step = init_step
            while n_evals < budget_cap and step >= min_step:
                improved = False
                for d_idx in polish_indices:
                    for direction in (-1.0, 1.0):
                        if n_evals >= budget_cap:
                            break
                        cand = best_x.copy()
                        cand[d_idx] = float(np.clip(cand[d_idx] + direction * step, 0.0, 1.0))
                        c_al, c_ev = _eval_vec(cand)
                        n_evals += 1
                        if is_better(c_ev, best_ev):
                            best_x = cand
                            best_al = c_al
                            best_ev = c_ev
                            improved = True
                            break
                    if n_evals >= budget_cap:
                        break
                history.append(
                    (n_evals, best_ev.cost.total_cost_usd, best_ev.penalized_objective_usd, total_violation(best_ev))
                )
                if not improved:
                    step *= 0.5

        mid_polish_done = False
        mid_polish_evals = max(16, int(0.06 * max_evals)) if use_polish else 0

        while n_evals < de_budget:
            order = sorted(
                range(pop_n),
                key=lambda k: (
                    0 if is_fully_feasible(pop_ev[k]) else 1,
                    total_violation(pop_ev[k]) if not is_fully_feasible(pop_ev[k]) else 0.0,
                    pop_ev[k].cost.total_cost_usd,
                ),
            )
            prog = min(1.0, float(n_evals - pop_n) / max(1.0, float(de_budget - pop_n)))
            p_top = max(2, int(round((0.15 - 0.10 * prog) * pop_n)))
            succ_f: list[float] = []
            succ_cr: list[float] = []

            for i in range(pop_n):
                if n_evals >= de_budget:
                    break
                f_i = float(rng.standard_cauchy() * 0.1 + mu_f)
                while f_i <= 0.0:
                    f_i = float(rng.standard_cauchy() * 0.1 + mu_f)
                f_i = min(1.0, f_i)
                cr_i = float(np.clip(rng.normal(mu_cr, 0.10), 0.05, 0.90))

                pbest_idx = int(order[int(rng.integers(0, p_top))])
                r1_choices = [k for k in range(pop_n) if k != i]
                r1 = int(rng.choice(r1_choices))

                pool_r2 = list(pop_x) + archive
                r2_idx = int(rng.integers(0, len(pool_r2)))
                while r2_idx == i or r2_idx == r1:
                    r2_idx = int(rng.integers(0, len(pool_r2)))
                x_r2 = pool_r2[r2_idx]

                mutant = (
                    pop_x[i]
                    + f_i * (pop_x[pbest_idx] - pop_x[i])
                    + f_i * (pop_x[r1] - x_r2)
                )
                mutant = np.clip(mutant, 0.0, 1.0)

                cross_mask = np.zeros(dim, dtype=bool)
                mode = float(rng.random())
                if mode < 0.35 and h_dim > 0:
                    cross_mask[:h_dim] = rng.random(h_dim) < cr_i
                    cross_mask[int(rng.integers(0, h_dim))] = True
                elif mode < 0.70 and v_dim > 0:
                    cross_mask[h_dim:] = rng.random(v_dim) < cr_i
                    cross_mask[h_dim + int(rng.integers(0, v_dim))] = True
                else:
                    cross_mask = rng.random(dim) < cr_i
                    cross_mask[int(rng.integers(0, dim))] = True
                trial = np.where(cross_mask, mutant, pop_x[i])

                t_al, t_ev = _eval_vec(trial)
                n_evals += 1

                if is_better(t_ev, pop_ev[i]):
                    archive.append(pop_x[i].copy())
                    if len(archive) > pop_n:
                        archive.pop(int(rng.integers(0, len(archive))))
                    pop_x[i] = trial
                    pop_al[i] = t_al
                    pop_ev[i] = t_ev
                    succ_f.append(f_i)
                    succ_cr.append(cr_i)
                    if is_better(t_ev, best_ev):
                        best_x = trial.copy()
                        best_al = t_al
                        best_ev = t_ev

            if succ_f:
                f_arr = np.asarray(succ_f, dtype=np.float64)
                lehmer_f = float(np.sum(f_arr**2) / max(np.sum(f_arr), 1e-12))
                mu_f = float(np.clip(0.9 * mu_f + 0.1 * lehmer_f, 0.18, 0.72))
            if succ_cr:
                mu_cr = float(np.clip(0.9 * mu_cr + 0.1 * float(np.mean(succ_cr)), 0.12, 0.75))

            history.append((n_evals, best_ev.cost.total_cost_usd, best_ev.penalized_objective_usd, total_violation(best_ev)))

            if use_polish and not mid_polish_done and n_evals >= int(0.52 * max_evals) and n_evals < de_budget:
                mid_polish_done = True
                mid_cap = min(de_budget, n_evals + mid_polish_evals)
                _run_coordinate_polish(mid_cap, init_step=0.04, min_step=0.01)
                # Reinject polished leader into population so second-half JADE exploits it
                best_slot = int(order[0])
                if is_better(best_ev, pop_ev[best_slot]):
                    pop_x[best_slot] = best_x.copy()
                    pop_al[best_slot] = best_al
                    pop_ev[best_slot] = best_ev

        # Stage 2B: Final memetic coordinate polish across u, n, r, tv, and dz
        if use_polish and n_evals < max_evals:
            _run_coordinate_polish(max_evals, init_step=0.04, min_step=0.005)

        alg_label = self.name
        if not use_stage1 and not use_polish:
            alg_label = "JADE_Repair_Only"
        elif not use_stage1:
            alg_label = "JADE+Repair(NoStage1)"
        elif not use_polish:
            alg_label = "TwoStageHybrid(NoPolish)"

        runtime = time.perf_counter() - t_start
        return OptimizationResult(
            algorithm_name=alg_label,
            profile_name=profile.name,
            regime_name=regime_name,
            corridor_id=corridor["id"],
            seed=seed,
            best_alignment=best_al,
            best_eval=best_ev,
            best_x=best_x,
            is_feasible=is_fully_feasible(best_ev),
            best_cost_usd=best_ev.cost.total_cost_usd,
            best_violation=total_violation(best_ev),
            convergence_history=history,
            n_evals=n_evals,
            runtime_s=runtime,
        )
