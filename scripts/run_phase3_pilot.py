"""Phase 3.4 pilot: Fair ablated benchmark + 3-corridor JTG vs. AASHTO optimization with V85/LCC & publication plots."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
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
from src.standards import load_standard_profile
from src.terrain import CorridorTerrain, OSMConstraints

CORRIDOR_LABELS = [
    "Corridor A (Hills)",
    "Corridor B (Mountain)",
    "Corridor C (Canyon)",
]

OKABE_ITO_STD = {
    "JTG_LIMIT": ("#D55E00", "-", "JTG_LIMIT"),
    "AASHTO_MIN": ("#0072B2", "--", "AASHTO_MIN"),
    "JTG_GENERAL": ("#009E73", ":", "JTG_GENERAL"),
}

PART_A_SPECS = [
    ("TwoStageHybrid", "#D55E00", "-", 2.4),
    ("JADE+Repair(NoStage1)", "#0072B2", "--", 2.0),
    ("DE+Repair", "#009E73", "-.", 1.9),
    ("GA+Repair", "#CC79A7", ":", 2.0),
    ("PSO+Repair", "#E69F00", (0, (4, 1.5, 1, 1.5)), 1.9),
    ("StandardDE", "#555555", "-", 1.6),
]


def _run_part_a_task(task: tuple[str, int, int, int]) -> dict:
    """Picklable worker for one Part A benchmark run."""
    algo_key, seed, max_evals, pop_size = task
    spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
    cfg = load_cost_config()
    jtg_lim = load_standard_profile("JTG_LIMIT")
    corr_b = spec["corridors"][1]
    ter_b = CorridorTerrain(ROOT / corr_b["local_dem_tif"])
    osm_b = OSMConstraints(ROOT / corr_b["local_osm_tif"])

    if algo_key == "TwoStageHybrid":
        res = TwoStageHybridOptimizer(pop_size=pop_size).optimize(
            corr_b, ter_b, osm_b, jtg_lim, "REGIME_CN_BASE", cfg, max_evals=max_evals, seed=seed,
            use_stage1=True, use_polish=True,
        )
    elif algo_key == "JADE+Repair(NoStage1)":
        res = TwoStageHybridOptimizer(pop_size=pop_size).optimize(
            corr_b, ter_b, osm_b, jtg_lim, "REGIME_CN_BASE", cfg, max_evals=max_evals, seed=seed,
            use_stage1=False, use_polish=True,
        )
    elif algo_key == "DE+Repair":
        res = StandardDE(pop_size=pop_size, apply_repair=True).optimize(
            corr_b, ter_b, osm_b, jtg_lim, "REGIME_CN_BASE", cfg, max_evals=max_evals, seed=seed,
        )
    elif algo_key == "GA+Repair":
        res = StandardGA(pop_size=pop_size, apply_repair=True).optimize(
            corr_b, ter_b, osm_b, jtg_lim, "REGIME_CN_BASE", cfg, max_evals=max_evals, seed=seed,
        )
    elif algo_key == "PSO+Repair":
        res = StandardPSO(pop_size=pop_size, apply_repair=True).optimize(
            corr_b, ter_b, osm_b, jtg_lim, "REGIME_CN_BASE", cfg, max_evals=max_evals, seed=seed,
        )
    elif algo_key == "StandardDE":
        res = StandardDE(pop_size=pop_size, apply_repair=False).optimize(
            corr_b, ter_b, osm_b, jtg_lim, "REGIME_CN_BASE", cfg, max_evals=max_evals, seed=seed,
        )
    else:
        raise ValueError(f"Unknown Part A algo key: {algo_key}")

    print(
        f"  {res.algorithm_name:22s} seed={seed} | feas={str(res.is_feasible):5s} | "
        f"cost=${res.best_cost_usd/1e6:7.2f}M | viol={res.best_violation:.4f} | "
        f"BTR={res.best_eval.cost.bridge_tunnel_ratio_pct:5.1f}% | t={res.runtime_s:.1f}s",
        flush=True,
    )
    return {
        "algo_key": algo_key,
        "seed": seed,
        "is_feasible": bool(res.is_feasible),
        "best_cost_musd": round(res.best_cost_usd / 1e6, 3),
        "best_violation": round(res.best_violation, 5),
        "runtime_s": round(res.runtime_s, 2),
        "history": [
            [int(nfe), round(c_usd / 1e6, 3), round(p_usd / 1e6, 3), round(viol, 6)]
            for (nfe, c_usd, p_usd, viol) in res.convergence_history
        ],
    }


def _plot_part_a(bench_data: dict, max_evals: int = 1500) -> Path:
    fig_a, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=250)
    grid_x = np.linspace(44, max_evals, 75)

    for algo_key, col, ls, lw in PART_A_SPECS:
        runs = bench_data[algo_key]
        feas_cnt = sum(1 for r in runs if r["is_feasible"])
        n_runs = len(runs)

        # Panel (a): Total constraint violation on log scale (1e-3 floor = Feasible)
        viol_curves = []
        feas_capex_grid = np.full((n_runs, len(grid_x)), np.nan, dtype=np.float64)
        for r_i, run in enumerate(runs):
            hist = run["history"]
            nfes = np.array([h[0] for h in hist], dtype=np.float64)
            costs = np.array([h[1] for h in hist], dtype=np.float64)
            viols = np.array([max(1e-3, float(h[3])) for h in hist], dtype=np.float64)
            viol_curves.append(np.interp(grid_x, nfes, viols))

            raw_viols = np.array([float(h[3]) for h in hist], dtype=np.float64)
            feas_idx = np.flatnonzero(raw_viols <= 1e-9)
            if len(feas_idx) > 0:
                first_feas_nfe = nfes[feas_idx[0]]
                c_interp = np.interp(grid_x, nfes[feas_idx], costs[feas_idx])
                feas_capex_grid[r_i, grid_x >= first_feas_nfe - 1e-6] = c_interp[grid_x >= first_feas_nfe - 1e-6]

        v_arr = np.asarray(viol_curves, dtype=np.float64)
        v_med = np.median(v_arr, axis=0)
        v_min = np.min(v_arr, axis=0)
        v_max = np.max(v_arr, axis=0)
        lbl_a = f"{algo_key} ({feas_cnt}/{n_runs} feas)"
        ax1.plot(grid_x, v_med, color=col, ls=ls, lw=lw, label=lbl_a)
        ax1.fill_between(grid_x, v_min, v_max, color=col, alpha=0.12)

        valid_cols = np.sum(~np.isnan(feas_capex_grid), axis=0) > 0
        if np.any(valid_cols):
            gx_sub = grid_x[valid_cols]
            sub = feas_capex_grid[:, valid_cols]
            c_med = np.nanmedian(sub, axis=0)
            c_min = np.nanmin(sub, axis=0)
            c_max = np.nanmax(sub, axis=0)
            ax2.plot(gx_sub, c_med, color=col, ls=ls, lw=lw, label=f"{algo_key} (${c_med[-1]:.1f}M)")
            ax2.fill_between(gx_sub, c_min, c_max, color=col, alpha=0.14)

    ax1.set_yscale("log")
    ax1.set_ylim(7e-4, 150.0)
    ax1.set_yticks([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2])
    ax1.set_yticklabels(["0 (Feas.)", r"$10^{-2}$", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
    ax1.axhline(1e-3, color="#222222", ls=":", lw=0.9, alpha=0.6)
    ax1.set_xlabel("Function Evaluations (NFE)", fontsize=10.5)
    ax1.set_ylabel("Total Constraint Violation (Dimensionless)", fontsize=10.5)
    ax1.set_title("(a) Feasibility Attainment & Violation Decay (Corridor B, JTG_LIMIT)", fontsize=11.0, fontweight="bold")
    ax1.tick_params(labelsize=9.2)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="center right", fontsize=8.4, framealpha=0.94)

    ax2.set_xlabel("Function Evaluations (NFE)", fontsize=10.5)
    ax2.set_ylabel("Best Feasible Construction CAPEX ($M USD)", fontsize=10.5)
    ax2.set_title("(b) Feasible Alignment CAPEX Convergence (Linear Scale)", fontsize=11.0, fontweight="bold")
    ax2.tick_params(labelsize=9.2)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.4, framealpha=0.94)
    ax2.text(
        0.97,
        0.58,
        "Curves: Median | Shaded: Min–Max (n=3)\nStandardDE (0/3 feas) omitted",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.90},
    )

    fig_a.suptitle(
        "Algorithmic & Seeding Ablation Benchmark on Corridor B (Mountain, JTG_LIMIT, 3 Seeds x 1,500 NFE)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig_a.tight_layout(rect=[0, 0, 1, 0.94])
    fig_a_path = ROOT / "experiments/phase3_algorithm_benchmark.png"
    fig_a.savefig(fig_a_path, dpi=300)
    plt.close(fig_a)
    print(f"\nSaved fair benchmark figure -> {fig_a_path}", flush=True)
    return fig_a_path


def _run_corridor_part_b(corridor_idx: int, max_evals: int = 3500, pop_size: int = 44) -> dict:
    """Worker evaluating all 3 standard profiles on one corridor (picklable for ProcessPoolExecutor)."""
    spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
    cfg = load_cost_config()
    profiles = [
        load_standard_profile("JTG_LIMIT"),
        load_standard_profile("AASHTO_MIN"),
        load_standard_profile("JTG_GENERAL"),
    ]
    corr = spec["corridors"][corridor_idx]
    cname = CORRIDOR_LABELS[corridor_idx]
    ter = CorridorTerrain(ROOT / corr["local_dem_tif"])
    osm = OSMConstraints(ROOT / corr["local_osm_tif"])
    opt_main = TwoStageHybridOptimizer(pop_size=pop_size)

    summary_dict: dict[str, dict] = {}
    profiles_dict: dict[str, dict] = {}
    for prof in profiles:
        res = opt_main.optimize(corr, ter, osm, prof, "REGIME_CN_BASE", cfg, max_evals=max_evals, seed=42)
        c = res.best_eval.cost
        samp = res.best_eval.sampled_3d
        st = res.best_eval.structures
        saf = evaluate_operating_speed_safety(res.best_alignment, samp, design_speed_kmh=80.0)
        lcc = evaluate_30yr_lcc(c, st, samp, safety=saf, regime_name="REGIME_CN_BASE", cost_cfg=cfg)
        print(
            f"  {cname:21s} | {prof.name:11s} | feas={str(res.is_feasible):5s} | "
            f"Cost=${c.total_cost_usd/1e6:7.2f}M (${c.cost_per_km_usd/1e6:5.2f}M/km) | "
            f"L={c.total_length_m/1000.0:5.2f}km | Br={c.bridge_length_m/1000.0:4.2f}km | "
            f"Tun={c.tunnel_length_m/1000.0:4.2f}km | BTR={c.bridge_tunnel_ratio_pct:4.1f}% | "
            f"Safety={saf.overall_safety_tier:4s} (L={saf.overall_lamm_tier},Trk={saf.truck_diff_tier}) | "
            f"30yrAg=${lcc.agency_lcc_30yr_usd/1e6:6.1f}M | viol={res.best_violation:.4f}",
            flush=True,
        )
        if not res.is_feasible:
            print(
                f"     Violations: {res.best_eval.compliance.violations_by_group} | "
                f"clr={st.clearance_violation:.3f}",
                flush=True,
            )
        summary_dict[prof.name] = {
            "is_feasible": res.is_feasible,
            "total_cost_musd": round(c.total_cost_usd / 1e6, 3),
            "cost_per_km_musd": round(c.cost_per_km_usd / 1e6, 3),
            "total_length_km": round(c.total_length_m / 1000.0, 3),
            "bridge_length_km": round(c.bridge_length_m / 1000.0, 3),
            "tunnel_length_km": round(c.tunnel_length_m / 1000.0, 3),
            "btr_pct": round(c.bridge_tunnel_ratio_pct, 2),
            "cut_mm3": round(c.cut_volume_m3 / 1e6, 3),
            "fill_mm3": round(c.fill_volume_m3 / 1e6, 3),
            "violation": round(res.best_violation, 5),
            "violations_by_group": res.best_eval.compliance.violations_by_group,
            "safety_v85": {
                "min_v85_kmh": round(saf.min_v85_kmh, 2),
                "mean_v85_kmh": round(saf.mean_v85_kmh, 2),
                "min_truck_v85_kmh": round(saf.min_truck_v85_kmh, 2),
                "max_car_truck_speed_diff_kmh": round(saf.max_car_truck_speed_diff_kmh, 2),
                "max_truck_speed_drop_kmh": round(saf.max_truck_speed_drop_kmh, 2),
                "truck_diff_tier": saf.truck_diff_tier,
                "lamm_crit1_max_diff_kmh": round(saf.lamm_crit1_max_diff_kmh, 2),
                "lamm_crit2_max_delta_v85_kmh": round(saf.lamm_crit2_max_delta_v85_kmh, 2),
                "overall_lamm_tier": saf.overall_lamm_tier,
                "overall_safety_tier": saf.overall_safety_tier,
                "ccr_gon_per_km": round(saf.ccr_gon_per_km, 2),
                "min_radius_used_m": round(saf.min_radius_used_m, 1) if np.isfinite(saf.min_radius_used_m) else None,
                "pct_steep_grade_gt3": round(saf.pct_steep_grade_gt3, 2),
            },
            "lcc_30yr": {
                "om_30yr_pv_musd": round(lcc.om_30yr_pv_usd / 1e6, 3),
                "agency_lcc_30yr_musd": round(lcc.agency_lcc_30yr_usd / 1e6, 3),
                "user_cost_30yr_pv_musd": round(lcc.user_cost_30yr_pv_usd / 1e6, 3),
                "total_social_lcc_30yr_musd": round(lcc.total_social_lcc_30yr_usd / 1e6, 3),
            },
            "runtime_s": round(res.runtime_s, 2),
        }
        profiles_dict[prof.name] = {
            "x": [round(float(v), 2) for v in samp.x],
            "y": [round(float(v), 2) for v in samp.y],
            "s": [round(float(v), 2) for v in samp.s],
            "z_ground": [round(float(v), 2) for v in samp.z_ground],
            "z_design": [round(float(v), 2) for v in samp.z_design],
            "total_cost_musd": round(c.total_cost_usd / 1e6, 3),
            "bridge_length_km": round(c.bridge_length_m / 1000.0, 3),
            "tunnel_length_km": round(c.tunnel_length_m / 1000.0, 3),
            "btr_pct": round(c.bridge_tunnel_ratio_pct, 2),
            "bridges": [[round(float(sp.start_station_m), 1), round(float(sp.end_station_m), 1)] for sp in st.bridges],
            "tunnels": [[round(float(sp.start_station_m), 1), round(float(sp.end_station_m), 1)] for sp in st.tunnels],
        }

    return {
        "corridor_idx": corridor_idx,
        "corridor_id": corr["id"],
        "cname": cname,
        "summary": summary_dict,
        "profiles": profiles_dict,
    }


def _plot_part_b_4x3(spec: dict, profiles_json: dict) -> Path:
    """Publication-quality 4x3 figure: Plan View + separate JTG_LIMIT, AASHTO_MIN & JTG_GENERAL profiles."""
    fig_b, axes = plt.subplots(
        4,
        3,
        figsize=(19.5, 16.0),
        dpi=300,
        gridspec_kw={"height_ratios": [1.35, 0.85, 0.85, 0.85]},
    )
    ls = LightSource(azdeg=315, altdeg=45)
    halo = [pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()]
    panel_tags = [
        ["(a)", "(b)", "(c)"],
        ["(d)", "(e)", "(f)"],
        ["(g)", "(h)", "(i)"],
        ["(j)", "(k)", "(l)"],
    ]

    for col_idx, corr in enumerate(spec["corridors"]):
        cname = CORRIDOR_LABELS[col_idx]
        corr_id = corr["id"]
        prof_by_std = profiles_json[corr_id]
        ter = CorridorTerrain(ROOT / corr["local_dem_tif"])
        osm = OSMConstraints(ROOT / corr["local_osm_tif"])
        stats = corr["measured_dem_stats"]
        ox_km, oy_km = stats["od_utm_origin_m"][0] / 1000.0, stats["od_utm_origin_m"][1] / 1000.0
        dx_km, dy_km = stats["od_utm_dest_m"][0] / 1000.0, stats["od_utm_dest_m"][1] / 1000.0

        # Row 0: Plan View with true GeoTIFF outer bounds, N-up grayscale hillshade, O/D, scale bar & North arrow
        ax_plan = axes[0, col_idx]
        extent = [
            ter.bounds.left / 1000.0,
            ter.bounds.right / 1000.0,
            ter.bounds.bottom / 1000.0,
            ter.bounds.top / 1000.0,
        ]
        elev_nup = ter.elev[::-1, :]
        shade = ls.hillshade(elev_nup, vert_exag=1.6, dx=ter.dx, dy=ter.dy)
        im_elev = ax_plan.imshow(elev_nup, extent=extent, origin="upper", cmap="Greys_r", alpha=0.82, aspect="equal")
        ax_plan.imshow(shade, extent=extent, origin="upper", cmap="gray", alpha=0.35, aspect="equal")
        cbar = fig_b.colorbar(im_elev, ax=ax_plan, fraction=0.036, pad=0.02)
        cbar.set_label("Elev. (m)", fontsize=9.2)
        cbar.ax.tick_params(labelsize=8.6)

        h_osm, w_osm = osm.shape
        ov = np.zeros((h_osm, w_osm, 4), dtype=np.float32)
        ov[osm.sensitive] = [0.18, 0.55, 0.22, 0.14]
        ov[osm.water == 1] = [0.34, 0.71, 0.91, 0.62]
        ov[osm.water == 2] = [0.00, 0.30, 0.80, 0.85]
        ov[osm.crossing > 0] = [0.42, 0.28, 0.18, 0.78]
        ov[osm.built] = [0.35, 0.08, 0.32, 0.75]
        ax_plan.imshow(ov, extent=extent, origin="upper", aspect="equal")

        for pname in ("JTG_GENERAL", "AASHTO_MIN", "JTG_LIMIT"):
            col, lstyle, _ = OKABE_ITO_STD[pname]
            pdata = prof_by_std[pname]
            px = np.asarray(pdata["x"], dtype=np.float64) / 1000.0
            py = np.asarray(pdata["y"], dtype=np.float64) / 1000.0
            ax_plan.plot(
                px,
                py,
                color=col,
                ls=lstyle,
                lw=2.1,
                path_effects=halo,
                zorder=5 if pname == "JTG_LIMIT" else 4,
            )

        ax_plan.scatter([ox_km], [oy_km], marker="^", s=74, facecolor="white", edgecolor="black", lw=1.2, zorder=8)
        ax_plan.scatter([dx_km], [dy_km], marker="s", s=64, facecolor="white", edgecolor="black", lw=1.2, zorder=8)
        o_off = (-0.45, -0.35) if col_idx == 1 else (0.25, 0.20)
        ax_plan.text(ox_km + o_off[0], oy_km + o_off[1], "O", fontsize=9.5, fontweight="bold", color="black", path_effects=halo, zorder=9)
        ax_plan.text(dx_km + 0.25, dy_km + 0.20, "D", fontsize=9.5, fontweight="bold", color="black", path_effects=halo, zorder=9)

        # 2 km scale bar (bottom-left) + North arrow (top-right)
        x0_s = extent[0] + 0.06 * (extent[1] - extent[0])
        y0_s = extent[2] + 0.06 * (extent[3] - extent[2])
        ax_plan.plot([x0_s, x0_s + 2.0], [y0_s, y0_s], color="black", lw=3.0, solid_capstyle="butt", path_effects=halo, zorder=9)
        ax_plan.text(x0_s + 1.0, y0_s + 0.30, "2 km", ha="center", va="bottom", fontsize=9.0, fontweight="bold", path_effects=halo, zorder=9)
        ax_plan.annotate(
            "N",
            xy=(0.93, 0.94),
            xytext=(0.93, 0.83),
            xycoords="axes fraction",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "black"},
            path_effects=halo,
            zorder=9,
        )

        ax_plan.set_title(f"{panel_tags[0][col_idx]} {cname}: Plan View", fontsize=11.4, fontweight="bold")
        ax_plan.set_xlabel(f"UTM Easting (km) [{corr['utm_epsg']}]", fontsize=9.5)
        ax_plan.set_ylabel("UTM Northing (km)", fontsize=9.5)
        ax_plan.tick_params(labelsize=8.8)

        # Shared elevation & chainage axes across Rows 1..3 for exact comparability
        jtg_p = prof_by_std["JTG_LIMIT"]
        aas_p = prof_by_std["AASHTO_MIN"]
        gen_p = prof_by_std["JTG_GENERAL"]
        z_all = (
            jtg_p["z_ground"] + jtg_p["z_design"]
            + aas_p["z_ground"] + aas_p["z_design"]
            + gen_p["z_ground"] + gen_p["z_design"]
        )
        z_min_col = float(min(z_all)) - 45.0
        z_max_col = float(max(z_all)) + 45.0
        x_max_col = max(float(jtg_p["s"][-1]), float(aas_p["s"][-1]), float(gen_p["s"][-1])) / 1000.0 * 1.02

        row_configs = [
            (1, "JTG_LIMIT", jtg_p),
            (2, "AASHTO_MIN", aas_p),
            (3, "JTG_GENERAL", gen_p),
        ]
        for row_idx, std_name, pdata in row_configs:
            col, lstyle, _ = OKABE_ITO_STD[std_name]
            ax_prof = axes[row_idx, col_idx]
            s_km = np.asarray(pdata["s"], dtype=np.float64) / 1000.0
            zg = np.asarray(pdata["z_ground"], dtype=np.float64)
            zd = np.asarray(pdata["z_design"], dtype=np.float64)

            ax_prof.fill_between(s_km, z_min_col, zg, color="#d9d2c5", alpha=0.72)
            for sp_start, sp_end in pdata["bridges"]:
                ax_prof.axvspan(sp_start / 1000.0, sp_end / 1000.0, color="#56B4E9", alpha=0.22)
            for sp_start, sp_end in pdata["tunnels"]:
                ax_prof.axvspan(sp_start / 1000.0, sp_end / 1000.0, color="#444444", alpha=0.22)
            ax_prof.plot(s_km, zd, color=col, ls=lstyle, lw=2.0)

            ax_prof.set_xlim(0.0, x_max_col)
            ax_prof.set_ylim(z_min_col, z_max_col)
            ax_prof.set_title(
                f"{panel_tags[row_idx][col_idx]} {std_name}: ${pdata['total_cost_musd']:.1f}M | "
                f"Br {pdata['bridge_length_km']:.2f}km | Tun {pdata['tunnel_length_km']:.2f}km | "
                f"BTR {pdata['btr_pct']:.1f}%",
                fontsize=10.5,
            )
            if row_idx == 3:
                ax_prof.set_xlabel("Station Chainage (km)", fontsize=9.5)
            ax_prof.set_ylabel("Elevation (m)", fontsize=9.5)
            ax_prof.tick_params(labelsize=8.8)
            ax_prof.grid(True, alpha=0.28)

    shared_handles = [
        Line2D([0], [0], color="#D55E00", ls="-", lw=2.4, label="JTG_LIMIT Grade / Route"),
        Line2D([0], [0], color="#0072B2", ls="--", lw=2.4, label="AASHTO_MIN Grade / Route"),
        Line2D([0], [0], color="#009E73", ls=":", lw=2.4, label="JTG_GENERAL Grade / Route"),
        Patch(facecolor="#d9d2c5", edgecolor="#999999", alpha=0.75, label="Centerline Ground Profile"),
        Patch(facecolor="#56B4E9", alpha=0.35, label="Bridge Span"),
        Patch(facecolor="#444444", alpha=0.35, label="Tunnel Span"),
        Patch(facecolor="#004DCC", alpha=0.80, label="Major River (OSM)"),
        Patch(facecolor="#56B4E9", alpha=0.62, label="Minor Stream (OSM)"),
        Patch(facecolor="#6B472E", alpha=0.78, label="Existing Road/Rail (OSM)"),
        Patch(facecolor="#591452", alpha=0.75, label="Built-Up (OSM)"),
        Patch(facecolor="#2E8B57", alpha=0.25, label="Protected Area (OSM)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="w", markeredgecolor="k", ms=8, label="Origin (O) / Dest (D, □)"),
    ]
    fig_b.legend(
        handles=shared_handles,
        loc="lower center",
        ncol=6,
        fontsize=9.2,
        frameon=True,
        facecolor="white",
        bbox_to_anchor=(0.5, 0.008),
    )
    fig_b.suptitle(
        "Optimal 3D Highway Alignments & Separate Centerline Profiles Across Terrain Tiers (REGIME_CN_BASE, 80 km/h)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig_b.tight_layout(rect=[0, 0.055, 1, 0.968])
    fig_b_path = ROOT / "experiments/phase3_pilot_jtg_vs_aashto.png"
    fig_b.savefig(fig_b_path, dpi=300)
    plt.close(fig_b)
    print(f"Saved 4x3 publication 3-corridor pilot figure -> {fig_b_path}", flush=True)
    return fig_b_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3.4 alignment optimization benchmark, pilot and plotting.")
    parser.add_argument("--skip-part-a", action="store_true", help="Skip Part A algorithm benchmark.")
    parser.add_argument("--part-a-only", action="store_true", help="Run Part A only.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip all optimization and redraw figures from cached JSONs.",
    )
    args = parser.parse_args(argv)

    spec = json.loads((ROOT / "data/corridors/corridors_spec.json").read_text(encoding="utf-8"))
    bench_path = ROOT / "experiments/phase3_benchmark_history.json"
    profiles_path = ROOT / "experiments/phase3_pilot_profiles.json"
    summary_path = ROOT / "experiments/phase3_pilot_summary.json"

    if args.plot_only:
        if bench_path.exists():
            bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
            _plot_part_a(bench_data)
        if not profiles_path.exists():
            raise FileNotFoundError(f"Cached profiles file not found: {profiles_path}")
        profiles_json = json.loads(profiles_path.read_text(encoding="utf-8"))
        _plot_part_b_4x3(spec, profiles_json)
        return 0

    if not args.skip_part_a:
        print("=== Part A: Fair Ablation Benchmark on Corridor B (JTG_LIMIT, max_evals=1500, 3 seeds) ===", flush=True)
        tasks_a = [
            (algo_key, seed, 1500, 44)
            for algo_key, *_ in PART_A_SPECS
            for seed in (0, 1, 2)
        ]
        try:
            with ProcessPoolExecutor(max_workers=3) as executor:
                res_a = list(executor.map(_run_part_a_task, tasks_a))
        except Exception as exc:
            print(f"  [Info] Part A parallel fallback to sequential ({exc})", flush=True)
            res_a = [_run_part_a_task(t) for t in tasks_a]
        bench_data: dict[str, list[dict]] = {k: [] for k, *_ in PART_A_SPECS}
        for item in res_a:
            bench_data[item["algo_key"]].append(item)
        for k in bench_data:
            bench_data[k].sort(key=lambda r: r["seed"])
        bench_path.write_text(json.dumps(bench_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _plot_part_a(bench_data, max_evals=1500)

    if args.part_a_only:
        return 0

    print("\n=== Part B: Standard Optimization Pilot (All 3 Corridors, REGIME_CN_BASE, max_evals=3500) ===", flush=True)
    corridor_indices = list(range(len(spec["corridors"])))
    try:
        with ProcessPoolExecutor(max_workers=3) as executor:
            worker_results = list(executor.map(_run_corridor_part_b, corridor_indices))
    except Exception as exc:
        print(f"  [Info] Parallel pool fallback to sequential ({exc})", flush=True)
        worker_results = [_run_corridor_part_b(idx) for idx in corridor_indices]

    worker_results.sort(key=lambda r: r["corridor_idx"])
    summary_json: dict[str, dict[str, dict]] = {}
    profiles_json: dict[str, dict[str, dict]] = {}
    for res in worker_results:
        summary_json[res["corridor_id"]] = res["summary"]
        profiles_json[res["corridor_id"]] = res["profiles"]

    summary_path.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    profiles_path.write_text(json.dumps(profiles_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _plot_part_b_4x3(spec, profiles_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
