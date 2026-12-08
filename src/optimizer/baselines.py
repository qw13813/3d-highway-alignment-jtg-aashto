"""Standard textbook metaheuristic baselines (GA, PSO, DE) without Stage 1 seeding or repair."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.cost_model import AlignmentEvaluation, evaluate_alignment_3d, load_cost_config
from src.geometry import Alignment3D
from src.standards.spec_loader import StandardProfile
from src.terrain import CorridorTerrain, OSMConstraints

from .encoding import CorridorCodec
from .stage2_joint_3d import OptimizationResult, is_better, is_fully_feasible, total_violation


class _BaseRandomMetaheuristic:
    """Shared setup for standard random-init penalty-based evolutionary baselines."""

    name = "Base"

    def __init__(
        self,
        pop_size: int = 44,
        n_h_pis: int = 7,
        n_v_pvis: int = 16,
        max_lateral_m: float = 5000.0,
        ds: float = 20.0,
        apply_repair: bool = False,
    ) -> None:
        self.pop_size = pop_size
        self.n_h_pis = n_h_pis
        self.n_v_pvis = n_v_pvis
        self.max_lateral_m = max_lateral_m
        self.ds = ds
        self.apply_repair = apply_repair

    def _make_codec_and_eval(
        self,
        corridor: dict[str, Any],
        terrain: CorridorTerrain,
        osm: OSMConstraints | None,
        profile: StandardProfile,
        regime_name: str,
        cost_cfg: dict[str, Any] | None,
        use_recoverable_foreslope: bool,
        soil_depth_scale: float,
        apply_repair: bool | None = None,
    ):
        cfg = cost_cfg if cost_cfg is not None else load_cost_config()
        stats = corridor["measured_dem_stats"]
        use_rep = self.apply_repair if apply_repair is None else apply_repair
        codec = CorridorCodec(
            origin_xy=tuple(stats["od_utm_origin_m"]),
            dest_xy=tuple(stats["od_utm_dest_m"]),
            origin_elev_m=float(stats["origin_elev_m"]),
            dest_elev_m=float(stats["dest_elev_m"]),
            terrain=terrain,
            profile=profile,
            n_h_pis=self.n_h_pis,
            n_v_pvis=self.n_v_pvis,
            max_lateral_m=self.max_lateral_m,
            tunnel_cut_threshold_m=float(cfg["structure_triggers"]["tunnel_cut_threshold_m"]),
            bridge_fill_threshold_m=float(cfg["structure_triggers"]["bridge_fill_threshold_m"]),
            osm=osm,
        )

        def _eval_vec(vec: np.ndarray) -> tuple[Alignment3D, AlignmentEvaluation]:
            al = codec.decode(vec, apply_repair=use_rep)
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

        return codec, _eval_vec


class StandardGA(_BaseRandomMetaheuristic):
    """Standard real-coded Genetic Algorithm (tournament + BLX-alpha + Gaussian mutation)."""

    name = "StandardGA"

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
        apply_repair: bool | None = None,
    ) -> OptimizationResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        use_rep = self.apply_repair if apply_repair is None else apply_repair
        codec, eval_vec = self._make_codec_and_eval(
            corridor, terrain, osm, profile, regime_name, cost_cfg, use_recoverable_foreslope, soil_depth_scale, apply_repair=use_rep
        )

        pop_n = min(self.pop_size, max(8, max_evals // 3))
        dim = codec.dim
        pop_x = rng.uniform(0.0, 1.0, size=(pop_n, dim))
        pop_al: list[Alignment3D] = []
        pop_ev: list[AlignmentEvaluation] = []
        n_evals = 0
        history: list[tuple[int, float, float, float]] = []

        best_idx = 0
        for i in range(pop_n):
            al, ev = eval_vec(pop_x[i])
            pop_al.append(al)
            pop_ev.append(ev)
            n_evals += 1
            if i > 0 and is_better(ev, pop_ev[best_idx]):
                best_idx = i

        best_x = pop_x[best_idx].copy()
        best_al = pop_al[best_idx]
        best_ev = pop_ev[best_idx]
        history.append((n_evals, best_ev.cost.total_cost_usd, best_ev.penalized_objective_usd, total_violation(best_ev)))

        while n_evals < max_evals:
            # Elitism: preserve best individual
            next_x = [best_x.copy()]
            next_al = [best_al]
            next_ev = [best_ev]

            while len(next_x) < pop_n and n_evals < max_evals:
                # Tournament selection (k=3) using Deb's feasibility-first rule
                def _select() -> np.ndarray:
                    cand = rng.integers(0, pop_n, size=3)
                    winner = int(cand[0])
                    for c in cand[1:]:
                        if is_better(pop_ev[int(c)], pop_ev[winner]):
                            winner = int(c)
                    return pop_x[winner]

                p1, p2 = _select(), _select()
                if rng.random() < 0.85:
                    alpha = 0.3
                    lo = np.minimum(p1, p2) - alpha * np.abs(p1 - p2)
                    hi = np.maximum(p1, p2) + alpha * np.abs(p1 - p2)
                    child = np.clip(rng.uniform(lo, hi), 0.0, 1.0)
                else:
                    child = p1.copy()

                mut_mask = rng.random(dim) < (2.0 / dim)
                if np.any(mut_mask):
                    child[mut_mask] = np.clip(
                        child[mut_mask] + rng.normal(0.0, 0.12, size=int(np.sum(mut_mask))), 0.0, 1.0
                    )

                c_al, c_ev = eval_vec(child)
                n_evals += 1
                next_x.append(child)
                next_al.append(c_al)
                next_ev.append(c_ev)
                if is_better(c_ev, best_ev):
                    best_x, best_al, best_ev = child.copy(), c_al, c_ev

            pop_x = np.asarray(next_x, dtype=np.float64)
            pop_al = next_al
            pop_ev = next_ev
            pop_n = len(pop_x)
            history.append((n_evals, best_ev.cost.total_cost_usd, best_ev.penalized_objective_usd, total_violation(best_ev)))

        return OptimizationResult(
            algorithm_name=f"{self.name}+Repair" if use_rep else self.name,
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
            runtime_s=time.perf_counter() - t0,
        )


class StandardPSO(_BaseRandomMetaheuristic):
    """Standard inertia-weighted Particle Swarm Optimization."""

    name = "StandardPSO"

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
        apply_repair: bool | None = None,
    ) -> OptimizationResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        use_rep = self.apply_repair if apply_repair is None else apply_repair
        codec, eval_vec = self._make_codec_and_eval(
            corridor, terrain, osm, profile, regime_name, cost_cfg, use_recoverable_foreslope, soil_depth_scale, apply_repair=use_rep
        )

        pop_n = min(self.pop_size, max(8, max_evals // 3))
        dim = codec.dim
        pos = rng.uniform(0.0, 1.0, size=(pop_n, dim))
        vel = rng.uniform(-0.15, 0.15, size=(pop_n, dim))
        pbest_x = pos.copy()
        pbest_ev: list[AlignmentEvaluation] = []
        n_evals = 0
        history: list[tuple[int, float, float, float]] = []

        gbest_idx = 0
        gbest_al: Alignment3D | None = None
        for i in range(pop_n):
            al, ev = eval_vec(pos[i])
            pbest_ev.append(ev)
            n_evals += 1
            if i == 0 or is_better(ev, pbest_ev[gbest_idx]):
                gbest_idx = i
                gbest_al = al

        gbest_x = pbest_x[gbest_idx].copy()
        gbest_ev = pbest_ev[gbest_idx]
        assert gbest_al is not None
        history.append((n_evals, gbest_ev.cost.total_cost_usd, gbest_ev.penalized_objective_usd, total_violation(gbest_ev)))

        while n_evals < max_evals:
            progress = min(1.0, n_evals / max(1, max_evals))
            w = 0.9 - 0.5 * progress
            for i in range(pop_n):
                if n_evals >= max_evals:
                    break
                r1 = rng.random(dim)
                r2 = rng.random(dim)
                vel[i] = np.clip(
                    w * vel[i] + 1.5 * r1 * (pbest_x[i] - pos[i]) + 1.5 * r2 * (gbest_x - pos[i]),
                    -0.25,
                    0.25,
                )
                pos[i] = np.clip(pos[i] + vel[i], 0.0, 1.0)
                al, ev = eval_vec(pos[i])
                n_evals += 1
                if is_better(ev, pbest_ev[i]):
                    pbest_x[i] = pos[i].copy()
                    pbest_ev[i] = ev
                if is_better(ev, gbest_ev):
                    gbest_x = pos[i].copy()
                    gbest_al = al
                    gbest_ev = ev
            history.append((n_evals, gbest_ev.cost.total_cost_usd, gbest_ev.penalized_objective_usd, total_violation(gbest_ev)))

        return OptimizationResult(
            algorithm_name=f"{self.name}+Repair" if use_rep else self.name,
            profile_name=profile.name,
            regime_name=regime_name,
            corridor_id=corridor["id"],
            seed=seed,
            best_alignment=gbest_al,
            best_eval=gbest_ev,
            best_x=gbest_x,
            is_feasible=is_fully_feasible(gbest_ev),
            best_cost_usd=gbest_ev.cost.total_cost_usd,
            best_violation=total_violation(gbest_ev),
            convergence_history=history,
            n_evals=n_evals,
            runtime_s=time.perf_counter() - t0,
        )


class StandardDE(_BaseRandomMetaheuristic):
    """Standard DE/rand/1/bin Differential Evolution without seeding or repair."""

    name = "StandardDE"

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
        apply_repair: bool | None = None,
    ) -> OptimizationResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        use_rep = self.apply_repair if apply_repair is None else apply_repair
        codec, eval_vec = self._make_codec_and_eval(
            corridor, terrain, osm, profile, regime_name, cost_cfg, use_recoverable_foreslope, soil_depth_scale, apply_repair=use_rep
        )

        pop_n = min(self.pop_size, max(8, max_evals // 3))
        dim = codec.dim
        pop_x = rng.uniform(0.0, 1.0, size=(pop_n, dim))
        pop_al: list[Alignment3D] = []
        pop_ev: list[AlignmentEvaluation] = []
        n_evals = 0
        history: list[tuple[int, float, float, float]] = []

        best_idx = 0
        for i in range(pop_n):
            al, ev = eval_vec(pop_x[i])
            pop_al.append(al)
            pop_ev.append(ev)
            n_evals += 1
            if i > 0 and is_better(ev, pop_ev[best_idx]):
                best_idx = i

        best_x = pop_x[best_idx].copy()
        best_al = pop_al[best_idx]
        best_ev = pop_ev[best_idx]
        history.append((n_evals, best_ev.cost.total_cost_usd, best_ev.penalized_objective_usd, total_violation(best_ev)))

        while n_evals < max_evals:
            for i in range(pop_n):
                if n_evals >= max_evals:
                    break
                choices = [k for k in range(pop_n) if k != i]
                r1, r2, r3 = rng.choice(choices, size=3, replace=False)
                mutant = np.clip(pop_x[r1] + 0.6 * (pop_x[r2] - pop_x[r3]), 0.0, 1.0)
                cross = rng.random(dim) < 0.8
                cross[int(rng.integers(0, dim))] = True
                trial = np.where(cross, mutant, pop_x[i])

                t_al, t_ev = eval_vec(trial)
                n_evals += 1
                if is_better(t_ev, pop_ev[i]):
                    pop_x[i] = trial
                    pop_al[i] = t_al
                    pop_ev[i] = t_ev
                    if is_better(t_ev, best_ev):
                        best_x, best_al, best_ev = trial.copy(), t_al, t_ev
            history.append((n_evals, best_ev.cost.total_cost_usd, best_ev.penalized_objective_usd, total_violation(best_ev)))

        return OptimizationResult(
            algorithm_name=f"{self.name}+Repair" if use_rep else self.name,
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
            runtime_s=time.perf_counter() - t0,
        )
