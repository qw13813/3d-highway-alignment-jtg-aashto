"""Statistical analysis (Wilcoxon/Mann-Whitney + Holm-Bonferroni + Cliff's delta) & 300-dpi Phase 4 figures."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PHASE4_DIR = ROOT / "experiments" / "phase4"
FIG_DIR = PHASE4_DIR / "figures"

CORRIDOR_NAMES = {
    0: "Corridor A (Hills)",
    1: "Corridor B (Mountain)",
    2: "Corridor C (Canyon)",
}
STD_COLORS = {
    "JTG_LIMIT": "#D55E00",
    "AASHTO_MIN": "#0072B2",
    "JTG_GENERAL": "#009E73",
}
PART_A_SPECS = [
    ("TwoStageHybrid", "#D55E00", "-", 2.4),
    ("PSO+Repair", "#E69F00", (0, (4, 1.5, 1, 1.5)), 1.9),
    ("JADE+Repair(NoStage1)", "#0072B2", "--", 2.0),
    ("GA+Repair", "#CC79A7", ":", 2.0),
    ("DE+Repair", "#009E73", "-.", 1.9),
    ("StandardDE", "#555555", "-", 1.6),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _summarize(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None, "mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(len(arr)),
        "median": round(float(med), 3),
        "q25": round(float(q25), 3),
        "q75": round(float(q75), 3),
        "iqr": round(float(q75 - q25), 3),
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _cliffs_delta(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    arr_a = np.asarray(a, dtype=np.float64)[:, None]
    arr_b = np.asarray(b, dtype=np.float64)[None, :]
    diff = arr_a - arr_b
    return float((np.sum(diff > 1e-9) - np.sum(diff < -1e-9)) / (len(a) * len(b)))


def _stat_compare(a: list[float], b: list[float], paired: bool = True) -> dict[str, Any]:
    if not a or not b:
        return {"p_raw": 1.0, "cliffs_delta": 0.0, "test": "none"}
    delta = round(_cliffs_delta(a, b), 4)
    if paired and len(a) == len(b):
        diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
        if np.all(np.abs(diffs) <= 1e-12):
            p_val = 1.0
        else:
            _, p_val = stats.wilcoxon(a, b, zero_method="wilcox")
        test_name = "wilcoxon"
    else:
        _, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        test_name = "mannwhitneyu"
    return {"p_raw": float(p_val), "cliffs_delta": delta, "test": test_name}


def _apply_holm(tests: list[dict[str, Any]]) -> None:
    m = len(tests)
    if m == 0:
        return
    order = sorted(range(m), key=lambda i: tests[i]["p_raw"])
    prev = 0.0
    for rank_idx, orig_idx in enumerate(order):
        adj = min(1.0, (m - rank_idx) * tests[orig_idx]["p_raw"])
        adj = max(prev, adj)
        prev = adj
        tests[orig_idx]["p_holm"] = round(float(adj), 6)


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def analyze_all() -> dict[str, Any]:
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    bench_rows = _load_jsonl(PHASE4_DIR / "exp3_algo_benchmark.jsonl")
    osm_off_rows = _load_jsonl(PHASE4_DIR / "exp4_osm_off_ablation.jsonl")
    main_rows = _load_jsonl(PHASE4_DIR / "exp1_main_matrix.jsonl")
    abl_rows = _load_jsonl(PHASE4_DIR / "exp2_clause_ablation.jsonl")
    sens_rows = _load_jsonl(PHASE4_DIR / "exp5_sensitivity.jsonl")

    summary: dict[str, Any] = {}
    md_lines: list[str] = ["# Phase 4 Statistical Summary & Publication Tables\n"]

    # 1. Part A Benchmark Analysis
    if bench_rows:
        by_alg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in bench_rows:
            by_alg[r["algorithm_name"]].append(r)

        prop_rows = sorted(by_alg.get("TwoStageHybrid", []), key=lambda x: x["seed"])
        prop_costs = [r["total_cost_musd"] for r in prop_rows if r["is_feasible"]]
        comp_tests: list[dict[str, Any]] = []
        bench_summary: dict[str, Any] = {}

        for alg, _, _, _ in PART_A_SPECS:
            runs = sorted(by_alg.get(alg, []), key=lambda x: x["seed"])
            feas_runs = [r for r in runs if r["is_feasible"]]
            feas_costs = [r["total_cost_musd"] for r in feas_runs]
            viols = [r["violation"] for r in runs]
            st_c = _summarize(feas_costs)
            st_v = _summarize(viols)
            cmp = {"p_raw": 1.0, "p_holm": 1.0, "cliffs_delta": 0.0}
            if alg not in ("TwoStageHybrid", "StandardDE") and feas_costs and prop_costs:
                # Pair by matching seed
                map_p = {r["seed"]: r["total_cost_musd"] for r in prop_rows if r["is_feasible"]}
                map_a = {r["seed"]: r["total_cost_musd"] for r in feas_runs}
                common = sorted(set(map_p) & set(map_a))
                cmp = _stat_compare([map_p[s] for s in common], [map_a[s] for s in common], paired=True)
                cmp["alg"] = alg
                comp_tests.append(cmp)
            bench_summary[alg] = {
                "n": len(runs),
                "feas_count": len(feas_runs),
                "feas_rate_pct": round(100.0 * len(feas_runs) / max(1, len(runs)), 1),
                "capex_musd": st_c,
                "violation": st_v,
                "runtime_s_mean": round(float(np.mean([r["runtime_s"] for r in runs])) if runs else 0.0, 1),
                "vs_proposed": cmp,
            }
        _apply_holm(comp_tests)
        summary["part_a_benchmark"] = bench_summary

        md_lines.append("## Table 1: Fair Algorithm & Seeding Benchmark (Corridor B, JTG_LIMIT, 15 Seeds x 1,500 NFE)\n")
        md_lines.append("| Algorithm | Feas. Rate | Median CAPEX ($M) | IQR ($M) | Best ($M) | Cliff's δ (vs Proposed) | Holm p-value |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for alg, _, _, _ in PART_A_SPECS:
            bs = bench_summary.get(alg, {})
            if not bs or bs["n"] == 0:
                continue
            sc = bs["capex_musd"]
            med_s = f"{sc['median']:.2f}" if _is_finite_num(sc["median"]) else "—"
            iqr_s = f"{sc['iqr']:.2f}" if _is_finite_num(sc["iqr"]) else "—"
            min_s = f"{sc['min']:.2f}" if _is_finite_num(sc["min"]) else "—"
            vs = bs["vs_proposed"]
            d_s = f"{vs['cliffs_delta']:+.2f}" if alg not in ("TwoStageHybrid", "StandardDE") else "—"
            p_s = _fmt_p(vs.get("p_holm", 1.0)) if alg not in ("TwoStageHybrid", "StandardDE") else "—"
            md_lines.append(f"| {alg} | {bs['feas_count']}/{bs['n']} ({bs['feas_rate_pct']:.0f}%) | {med_s} | {iqr_s} | {min_s} | {d_s} | {p_s} |")
        md_lines.append("*Note: Paired two-sided Wilcoxon signed-rank tests vs. `TwoStageHybrid` with Holm-Bonferroni correction across the m=4 repaired baselines (`StandardDE` excluded: 0/15 feasible).*\n")

    # 2. Main Matrix Analysis (Exp 1)
    if main_rows:
        cells: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in main_rows:
            cells[(r["corridor_idx"], r["regime_name"], r["profile_name"])].append(r)

        main_summary: dict[str, Any] = {}
        jtg_vs_aashto_tests: list[dict[str, Any]] = []
        gen_vs_lim_tests: list[dict[str, Any]] = []

        md_lines.append("## Table 2: Main Multi-Seed Matrix (15 Seeds x 3 Corridors x 3 Standards x 2 Cost Regimes)\n")
        md_lines.append("| Corridor | Regime | Standard | Feas. | CAPEX Med (IQR) $M | Best ($M) | BTR Med (IQR) % | Lamm II (km/h) | Truck Drop (km/h) | 20k Social LCC ($M) |")
        md_lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for cidx in (0, 1, 2):
            for reg in ("REGIME_CN_BASE", "REGIME_INTL_HIGH_STRUCT"):
                for prof in ("JTG_LIMIT", "JTG_GENERAL", "AASHTO_MIN"):
                    rs = sorted(cells.get((cidx, reg, prof), []), key=lambda x: x["seed"])
                    feas = [r for r in rs if r["is_feasible"]]
                    key_s = f"C{cidx}|{reg}|{prof}"
                    c_st = _summarize([r["total_cost_musd"] for r in feas])
                    b_st = _summarize([r["btr_pct"] for r in feas])
                    t_st = _summarize([r["tunnel_length_km"] for r in feas])
                    br_st = _summarize([r["bridge_length_km"] for r in feas])
                    l2_st = _summarize([r["lamm_crit2_max_delta_v85_kmh"] for r in feas])
                    td_st = _summarize([r["max_truck_speed_drop_kmh"] for r in feas])
                    soc10 = _summarize([r["lcc_10k"]["social_musd"] for r in feas])
                    soc20 = _summarize([r["lcc_20k"]["social_musd"] for r in feas])
                    soc35 = _summarize([r["lcc_35k"]["social_musd"] for r in feas])
                    ag20 = _summarize([r["lcc_20k"]["agency_musd"] for r in feas])
                    main_summary[key_s] = {
                        "n": len(rs),
                        "feas_count": len(feas),
                        "capex_musd": c_st,
                        "btr_pct": b_st,
                        "tunnel_km": t_st,
                        "bridge_km": br_st,
                        "lamm_crit2": l2_st,
                        "truck_drop_kmh": td_st,
                        "agency_20k_musd": ag20,
                        "social_10k_musd": soc10,
                        "social_20k_musd": soc20,
                        "social_35k_musd": soc35,
                    }
                    if rs:
                        md_lines.append(
                            f"| {CORRIDOR_NAMES[cidx]} | {reg.replace('REGIME_', '')} | {prof} | "
                            f"{len(feas)}/{len(rs)} | {c_st['median']:.2f} ({c_st['iqr']:.2f}) | "
                            f"{c_st['min']:.2f} | {b_st['median']:.1f} ({b_st['iqr']:.1f}) | {l2_st['median']:.2f} | "
                            f"{td_st['median']:.1f} | {soc20['median']:.1f} |"
                        )

                # Paired JTG_LIMIT vs AASHTO_MIN & JTG_GENERAL vs JTG_LIMIT
                lim_map = {r["seed"]: r for r in cells.get((cidx, reg, "JTG_LIMIT"), []) if r["is_feasible"]}
                aas_map = {r["seed"]: r for r in cells.get((cidx, reg, "AASHTO_MIN"), []) if r["is_feasible"]}
                gen_map = {r["seed"]: r for r in cells.get((cidx, reg, "JTG_GENERAL"), []) if r["is_feasible"]}
                common_la = sorted(set(lim_map) & set(aas_map))
                if common_la:
                    t_la = _stat_compare(
                        [lim_map[s]["total_cost_musd"] for s in common_la],
                        [aas_map[s]["total_cost_musd"] for s in common_la],
                        paired=True,
                    )
                    t_la["cell"] = f"C{cidx}|{reg}|JTG_LIMIT_vs_AASHTO"
                    t_la["delta_capex_med_musd"] = round(
                        main_summary[f"C{cidx}|{reg}|JTG_LIMIT"]["capex_musd"]["median"]
                        - main_summary[f"C{cidx}|{reg}|AASHTO_MIN"]["capex_musd"]["median"],
                        3,
                    )
                    jtg_vs_aashto_tests.append(t_la)
                common_gl = sorted(set(gen_map) & set(lim_map))
                if common_gl:
                    t_gl = _stat_compare(
                        [gen_map[s]["total_cost_musd"] for s in common_gl],
                        [lim_map[s]["total_cost_musd"] for s in common_gl],
                        paired=True,
                    )
                    t_gl["cell"] = f"C{cidx}|{reg}|JTG_GENERAL_vs_JTG_LIMIT"
                    gen_vs_lim_tests.append(t_gl)

        _apply_holm(jtg_vs_aashto_tests)
        _apply_holm(gen_vs_lim_tests)
        summary["main_matrix"] = main_summary
        summary["main_pairwise_tests"] = {"jtg_vs_aashto": jtg_vs_aashto_tests, "gen_vs_limit": gen_vs_lim_tests}

        md_lines.append("\n### Main Pairwise Wilcoxon + Holm-Bonferroni Tests (`JTG_LIMIT` vs `AASHTO_MIN`)\n")
        md_lines.append("| Cell | Median ΔCAPEX ($M) | Cliff's δ | Holm p-value |")
        md_lines.append("| :--- | :---: | :---: | :---: |")
        for t in jtg_vs_aashto_tests:
            md_lines.append(f"| {t['cell']} | {t['delta_capex_med_musd']:+.2f} | {t['cliffs_delta']:+.2f} | {_fmt_p(t['p_holm'])} |")
        md_lines.append("\n### Subset Dominance Check (`JTG_GENERAL` vs `JTG_LIMIT`)\n")
        md_lines.append("| Cell | Cliff's δ | Holm p-value |")
        md_lines.append("| :--- | :---: | :---: |")
        for t in gen_vs_lim_tests:
            md_lines.append(f"| {t['cell']} | {t['cliffs_delta']:+.2f} | {_fmt_p(t['p_holm'])} |")
        md_lines.append("*Note: Paired two-sided Wilcoxon signed-rank tests (n=15 seeds) with Holm-Bonferroni correction applied separately per pairwise family (m=6 for `JTG_LIMIT vs AASHTO_MIN`; m=6 for `JTG_GENERAL vs JTG_LIMIT`).*\n")

    # 3. Clause-Level Ablation (Exp 2)
    if abl_rows and main_rows:
        abl_cells: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for r in abl_rows:
            abl_cells[(r["corridor_idx"], r["profile_name"])].append(r)

        abl_summary: dict[str, Any] = {}
        md_lines.append("## Table 3: Clause-by-Clause Attribution (Swapping JTG Clauses into AASHTO_MIN, 10 Seeds, CN_BASE)\n")
        md_lines.append("| Corridor | Swapped Clause(s) | Feas. | Med CAPEX ($M) | ΔCAPEX vs AASHTO ($M) | Med BTR (%) | ΔBTR (pp) | Holm p-value |")
        md_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for cidx in (1, 2):
            base_rows = [
                r for r in main_rows
                if r["corridor_idx"] == cidx and r["regime_name"] == "REGIME_CN_BASE" and r["profile_name"] == "AASHTO_MIN" and r["is_feasible"] and r["seed"] < 10
            ]
            base_map = {r["seed"]: r for r in base_rows}
            base_med_c = float(np.median([r["total_cost_musd"] for r in base_rows])) if base_rows else 0.0
            base_med_b = float(np.median([r["btr_pct"] for r in base_rows])) if base_rows else 0.0
            c_tests: list[dict[str, Any]] = []

            for pspec in ("ABLATION:G1", "ABLATION:G2", "ABLATION:G3", "ABLATION:G4", "ABLATION:G5", "ABLATION:G6", "ABLATION:G4+G6"):
                rs = [r for r in abl_cells.get((cidx, pspec), []) if r["is_feasible"]]
                st_c = _summarize([r["total_cost_musd"] for r in rs])
                st_b = _summarize([r["btr_pct"] for r in rs])
                d_c = round(float(st_c["median"]) - base_med_c, 3) if _is_finite_num(st_c["median"]) else 0.0
                d_b = round(float(st_b["median"]) - base_med_b, 2) if _is_finite_num(st_b["median"]) else 0.0
                rs_map = {r["seed"]: r for r in rs}
                common = sorted(set(base_map) & set(rs_map))
                cmp = _stat_compare(
                    [rs_map[s]["total_cost_musd"] for s in common],
                    [base_map[s]["total_cost_musd"] for s in common],
                    paired=True,
                )
                cmp["key"] = f"C{cidx}|{pspec}"
                c_tests.append(cmp)
                abl_summary[f"C{cidx}|{pspec}"] = {
                    "n": len(abl_cells.get((cidx, pspec), [])),
                    "feas_count": len(rs),
                    "capex_musd": st_c,
                    "btr_pct": st_b,
                    "delta_capex_musd": d_c,
                    "delta_btr_pp": d_b,
                    "vs_aashto": cmp,
                }
            _apply_holm(c_tests)
            for pspec in ("ABLATION:G1", "ABLATION:G2", "ABLATION:G3", "ABLATION:G4", "ABLATION:G5", "ABLATION:G6", "ABLATION:G4+G6"):
                entry = abl_summary[f"C{cidx}|{pspec}"]
                md_lines.append(
                    f"| {CORRIDOR_NAMES[cidx]} | {pspec.replace('ABLATION:', '+')} | {entry['feas_count']}/{entry['n']} | "
                    f"{entry['capex_musd']['median']:.2f} | {entry['delta_capex_musd']:+.2f} | "
                    f"{entry['btr_pct']['median']:.1f} | {entry['delta_btr_pp']:+.1f} | {_fmt_p(entry['vs_aashto']['p_holm'])} |"
                )
        summary["clause_ablation"] = abl_summary
        md_lines.append("*Note: Paired two-sided Wilcoxon signed-rank tests vs. `AASHTO_MIN` baseline (seeds 0–9, n=10) with Holm-Bonferroni correction per corridor (m=7 tests per corridor).*\n")

    # 4. OSM-off Deconfounding (Exp 4, strictly matched seeds 0-9) & Sensitivity (Exp 5)
    if osm_off_rows and main_rows:
        osm_summary: dict[str, Any] = {}
        osm_off_tests: list[dict[str, Any]] = []
        md_lines.append("## Table 4: OSM-Off De-Confounding Check (Matched Seeds 0–9, n=10, CN_BASE)\n")
        md_lines.append("| Corridor | OSM-On Med JTG / AASHTO ($M) | OSM-Off Med JTG / AASHTO ($M) | OSM-On Δ ($M) | OSM-Off Δ ($M) | OSM-Off Cliff's δ | OSM-Off Holm p |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cidx in (0, 1, 2):
            on_j_map = {
                r["seed"]: r["total_cost_musd"] for r in main_rows
                if r["corridor_idx"] == cidx and r["regime_name"] == "REGIME_CN_BASE" and r["profile_name"] == "JTG_LIMIT" and r["is_feasible"] and r["seed"] < 10
            }
            on_a_map = {
                r["seed"]: r["total_cost_musd"] for r in main_rows
                if r["corridor_idx"] == cidx and r["regime_name"] == "REGIME_CN_BASE" and r["profile_name"] == "AASHTO_MIN" and r["is_feasible"] and r["seed"] < 10
            }
            off_j_map = {
                r["seed"]: r["total_cost_musd"] for r in osm_off_rows
                if r["corridor_idx"] == cidx and r["profile_name"] == "JTG_LIMIT" and r["is_feasible"] and r["seed"] < 10
            }
            off_a_map = {
                r["seed"]: r["total_cost_musd"] for r in osm_off_rows
                if r["corridor_idx"] == cidx and r["profile_name"] == "AASHTO_MIN" and r["is_feasible"] and r["seed"] < 10
            }
            on_j = [on_j_map[s] for s in sorted(on_j_map)]
            on_a = [on_a_map[s] for s in sorted(on_a_map)]
            off_j = [off_j_map[s] for s in sorted(off_j_map)]
            off_a = [off_a_map[s] for s in sorted(off_a_map)]
            common_off = sorted(set(off_j_map) & set(off_a_map))
            cmp_off = _stat_compare([off_j_map[s] for s in common_off], [off_a_map[s] for s in common_off], paired=True)
            cmp_off["corridor_idx"] = cidx
            osm_off_tests.append(cmp_off)

            mj_on = float(np.median(on_j)) if on_j else math.nan
            ma_on = float(np.median(on_a)) if on_a else math.nan
            mj_off = float(np.median(off_j)) if off_j else math.nan
            ma_off = float(np.median(off_a)) if off_a else math.nan
            osm_summary[f"C{cidx}"] = {
                "matched_seeds": "0-9",
                "osm_on_jtg": _summarize(on_j),
                "osm_on_aashto": _summarize(on_a),
                "osm_off_jtg": _summarize(off_j),
                "osm_off_aashto": _summarize(off_a),
                "osm_on_diff_musd": round(mj_on - ma_on, 3) if math.isfinite(mj_on) and math.isfinite(ma_on) else None,
                "osm_off_diff_musd": round(mj_off - ma_off, 3) if math.isfinite(mj_off) and math.isfinite(ma_off) else None,
                "osm_off_vs_aashto": cmp_off,
            }
        _apply_holm(osm_off_tests)
        for cidx in (0, 1, 2):
            entry = osm_summary[f"C{cidx}"]
            mj_on = entry["osm_on_jtg"]["median"]
            ma_on = entry["osm_on_aashto"]["median"]
            mj_off = entry["osm_off_jtg"]["median"]
            ma_off = entry["osm_off_aashto"]["median"]
            d_on = entry["osm_on_diff_musd"]
            d_off = entry["osm_off_diff_musd"]
            cmp_off = entry["osm_off_vs_aashto"]
            md_lines.append(
                f"| {CORRIDOR_NAMES[cidx]} | {mj_on:.2f} / {ma_on:.2f} | {mj_off:.2f} / {ma_off:.2f} | "
                f"{d_on:+.2f} | {d_off:+.2f} | {cmp_off['cliffs_delta']:+.2f} | {_fmt_p(cmp_off['p_holm'])} |"
            )
        summary["osm_off_deconfounding"] = osm_summary
        md_lines.append("*Note: Strictly matched seeds 0–9 (n=10) for both OSM-On (`exp1`) and OSM-Off (`exp4`). Paired two-sided Wilcoxon signed-rank tests for OSM-Off `JTG_LIMIT vs AASHTO_MIN` with Holm-Bonferroni correction across the m=3 corridors.*\n")

    if sens_rows:
        sens_summary: dict[str, Any] = {}
        md_lines.append("## Table 5: Unit-Cost (+/-30%) & Alpine e_max=6% Sensitivity (5 Seeds, CN_BASE)\n")
        md_lines.append("| Corridor | Scenario Tag | Standard | Feas. | Med CAPEX ($M) | Med BTR (%) |")
        md_lines.append("| :--- | :--- | :--- | :---: | :---: | :---: |")
        sens_groups: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in sens_rows:
            sens_groups[(r["corridor_idx"], r["sensitivity_tag"], r["profile_name"])].append(r)
        for (cidx, tag, prof), rs in sorted(sens_groups.items()):
            feas = [r for r in rs if r["is_feasible"]]
            sc = _summarize([r["total_cost_musd"] for r in feas])
            sb = _summarize([r["btr_pct"] for r in feas])
            sens_summary[f"C{cidx}|{tag}|{prof}"] = {"capex_musd": sc, "btr_pct": sb, "n": len(rs), "feas_count": len(feas)}
            md_lines.append(f"| {CORRIDOR_NAMES[cidx]} | {tag} | {prof} | {len(feas)}/{len(rs)} | {sc['median']:.2f} | {sb['median']:.1f} |")
        summary["sensitivity"] = sens_summary
        md_lines.append("")

    (PHASE4_DIR / "phase4_statistical_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (PHASE4_DIR / "phase4_tables.md").write_text("\n".join(md_lines), encoding="utf-8")

    # ---- Plotting 5 Publication Figures (300 dpi) ----
    _plot_fig1_bench(bench_rows, summary.get("part_a_benchmark", {}))
    _plot_fig2_main_matrix(main_rows)
    _plot_fig3_tornado(summary.get("clause_ablation", {}))
    _plot_fig4_safety_lcc(main_rows)
    _plot_fig5_osm_and_sens(main_rows, osm_off_rows, sens_rows)
    print(f"Saved Phase 4 statistical summary, tables & 5 figures -> {PHASE4_DIR}", flush=True)
    return summary


def _plot_fig1_bench(bench_rows: list[dict[str, Any]], bench_summary: dict[str, Any]) -> None:
    if not bench_rows:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300)
    by_alg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in bench_rows:
        by_alg[r["algorithm_name"]].append(r)

    grid_x = np.linspace(44, 1500, 75)
    box_data: list[list[float]] = []
    box_labels: list[str] = []
    box_colors: list[str] = []

    for alg, col, ls, lw in PART_A_SPECS:
        runs = by_alg.get(alg, [])
        if not runs:
            continue
        feas_grid = np.full((len(runs), len(grid_x)), np.nan, dtype=np.float64)
        final_costs: list[float] = []
        for idx_r, r in enumerate(runs):
            if r["is_feasible"]:
                final_costs.append(r["total_cost_musd"])
            hist = r.get("history", [])
            if hist:
                nfes = np.array([h[0] for h in hist], dtype=np.float64)
                costs = np.array([h[1] for h in hist], dtype=np.float64)
                viols = np.array([h[3] for h in hist], dtype=np.float64)
                fi = np.flatnonzero(viols <= 1e-9)
                if len(fi) > 0:
                    c_int = np.interp(grid_x, nfes[fi], costs[fi])
                    feas_grid[idx_r, grid_x >= nfes[fi][0] - 1e-6] = c_int[grid_x >= nfes[fi][0] - 1e-6]
        valid = np.sum(~np.isnan(feas_grid), axis=0) > 0
        if np.any(valid):
            gx = grid_x[valid]
            sub = feas_grid[:, valid]
            med = np.nanmedian(sub, axis=0)
            q25 = np.nanpercentile(sub, 25.0, axis=0)
            q75 = np.nanpercentile(sub, 75.0, axis=0)
            ax1.plot(gx, med, color=col, ls=ls, lw=lw, label=f"{alg} (${med[-1]:.1f}M)")
            ax1.fill_between(gx, q25, q75, color=col, alpha=0.14)
        if final_costs:
            box_data.append(final_costs)
            short_lbl = alg.replace("JADE+Repair(NoStage1)", "JADE+Rep\n(NoStg1)").replace("+Repair", "\n+Rep")
            box_labels.append(short_lbl)
            box_colors.append(col)

    ax1.set_xlabel("Function Evaluations (NFE)", fontsize=10.5)
    ax1.set_ylabel("Best Feasible Construction CAPEX ($M USD)", fontsize=10.5)
    ax1.set_title("(a) 15-Seed Convergence (Median & IQR)", fontsize=11.0, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.4, framealpha=0.94)
    ax1.grid(True, alpha=0.28)
    ax1.text(
        0.03, 0.04, "StandardDE (no repair): 0/15 feasible",
        transform=ax1.transAxes, fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f5f5f5", "edgecolor": "#bbbbbb"},
    )

    if box_data:
        bp = ax2.boxplot(box_data, tick_labels=box_labels, patch_artist=True, widths=0.55)
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
        for med_line in bp["medians"]:
            med_line.set_color("black")
            med_line.set_linewidth(1.8)
        for i, vals in enumerate(box_data):
            med_v = float(np.median(vals))
            top_v = float(np.max(vals))
            ax2.text(
                i + 1,
                top_v + 5.0,
                f"${med_v:.1f}M",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.90},
            )
        global_max = max(float(np.max(vals)) for vals in box_data)
        ax2.set_ylim(top=global_max + 34.0)
    ax2.set_ylabel("Final Feasible CAPEX ($M USD)", fontsize=10.5)
    ax2.set_title("(b) Final CAPEX Distribution (15 Seeds)", fontsize=11.0, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.28)
    ax2.tick_params(labelsize=9.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_algo_benchmark_15seed.png", dpi=300)
    plt.close(fig)


def _plot_fig2_main_matrix(main_rows: list[dict[str, Any]]) -> None:
    if not main_rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=300)
    stds = ["JTG_LIMIT", "JTG_GENERAL", "AASHTO_MIN"]
    x_base = np.arange(3)
    width = 0.24
    offsets = [-width, 0.0, width]

    panel_tags = [["(a)", "(b)"], ["(c)", "(d)"]]
    for col_idx, reg in enumerate(("REGIME_CN_BASE", "REGIME_INTL_HIGH_STRUCT")):
        reg_lbl = "China Base (1.0x)" if reg == "REGIME_CN_BASE" else "Intl High-Structure (Br 1.3x / Tun 1.8x)"
        for row_idx, (metric_key, ylabel, title_prefix) in enumerate((
            ("total_cost_musd", "Construction CAPEX ($M USD)", "CAPEX"),
            ("btr_pct", "Bridge-Tunnel Ratio BTR (%)", "BTR"),
        )):
            ax = axes[row_idx, col_idx]
            for s_i, std in enumerate(stds):
                meds, err_lo, err_hi = [], [], []
                for cidx in (0, 1, 2):
                    vals = [
                        r[metric_key] for r in main_rows
                        if r["corridor_idx"] == cidx and r["regime_name"] == reg and r["profile_name"] == std and r["is_feasible"]
                    ]
                    if vals:
                        q25, m, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                    else:
                        q25, m, q75 = 0.0, 0.0, 0.0
                    meds.append(float(m))
                    err_lo.append(float(m - q25))
                    err_hi.append(float(q75 - m))
                pos = x_base + offsets[s_i]
                ax.bar(
                    pos, meds, width=width * 0.92, yerr=[err_lo, err_hi], capsize=3.5,
                    color=STD_COLORS[std], alpha=0.82, edgecolor="black", linewidth=0.6,
                    label=std if (row_idx == 0 and col_idx == 0) else None,
                )
            ax.set_xticks(x_base)
            ax.set_xticklabels(["Corridor A\n(Hills)", "Corridor B\n(Mountain)", "Corridor C\n(Canyon)"], fontsize=9.2)
            ax.set_ylabel(ylabel, fontsize=10.0)
            ax.set_title(f"{panel_tags[row_idx][col_idx]} {title_prefix}: {reg_lbl}", fontsize=10.6, fontweight="bold")
            ax.grid(True, axis="y", alpha=0.28)
            if row_idx == 1:
                ax.set_ylim(0, 100)

    capex_top = max(740.0, float(axes[0, 0].get_ylim()[1]), float(axes[0, 1].get_ylim()[1]))
    axes[0, 0].set_ylim(0.0, capex_top)
    axes[0, 1].set_ylim(0.0, capex_top)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10.0, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG_DIR / "fig2_main_capex_btr_regimes.png", dpi=300)
    plt.close(fig)


def _plot_fig3_tornado(abl_summary: dict[str, Any]) -> None:
    if not abl_summary:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300, sharey=True)
    swaps = ["ABLATION:G1", "ABLATION:G2", "ABLATION:G3", "ABLATION:G4", "ABLATION:G5", "ABLATION:G6", "ABLATION:G4+G6"]
    labels = [
        "G1 (Cross-section)",
        r"G2 ($R_{\min}$ & Spiral)",
        r"G3 ($6V/2V$ Tangents)",
        "G4 (Grade & Tbl 8.3.5)",
        r"G5 (Crest/Sag $K$ & $L_v$)",
        "G6 (Bridge/Tunnel Grade)",
        "G4 + G6 (Coupled Vert.)",
    ]
    y_pos = np.arange(len(swaps))

    for ax_i, cidx in enumerate((1, 2)):
        ax = axes[ax_i]
        d_capex = [abl_summary.get(f"C{cidx}|{sw}", {}).get("delta_capex_musd", 0.0) for sw in swaps]
        d_btr = [abl_summary.get(f"C{cidx}|{sw}", {}).get("delta_btr_pp", 0.0) for sw in swaps]
        p_holms = [
            float(abl_summary.get(f"C{cidx}|{sw}", {}).get("vs_aashto", {}).get("p_holm", 1.0))
            for sw in swaps
        ]
        for yi, (dc, db, ph) in enumerate(zip(d_capex, d_btr, p_holms)):
            col = "#D55E00" if dc >= 0 else "#0072B2"
            is_sig = ph < 0.05
            ax.barh(
                yi,
                dc,
                color=col,
                alpha=0.84 if is_sig else 0.30,
                hatch="" if is_sig else "//",
                edgecolor="black",
                linewidth=0.75 if is_sig else 0.65,
            )
            off = 2.4 if dc >= 0 else -2.4
            ha = "left" if dc >= 0 else "right"
            sig_tag = "*" if is_sig else " (n.s.)"
            ax.text(
                dc + off,
                yi,
                f"{dc:+.1f}M ({db:+.1f}pp){sig_tag}",
                va="center",
                ha=ha,
                fontsize=8.1,
                fontweight="bold" if is_sig else "normal",
                color="#111111" if is_sig else "#444444",
            )
        ax.axvline(0.0, color="black", lw=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.4)
        ax.set_xlabel("Median CAPEX Change vs. AASHTO_MIN Baseline ($M USD)", fontsize=9.8)
        ttl_tag = "(a) Corridor B (Mountain)" if cidx == 1 else "(b) Corridor C (Canyon)"
        ax.set_title(ttl_tag, fontsize=10.8, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.28)
        lo_x = min(0.0, min(d_capex))
        hi_x = max(0.0, max(d_capex))
        span = max(25.0, hi_x - lo_x)
        ax.set_xlim(lo_x - 0.44 * span, hi_x + 0.44 * span)

    legend_handles = [
        Patch(facecolor="#D55E00", edgecolor="black", alpha=0.84, label="CAPEX Increase (Solid *: $p_{\\mathrm{Holm}} < 0.05$)"),
        Patch(facecolor="#0072B2", edgecolor="black", alpha=0.84, label="CAPEX Reduction (Solid *: $p_{\\mathrm{Holm}} < 0.05$)"),
        Patch(facecolor="#888888", edgecolor="black", alpha=0.30, hatch="//", label="Non-significant (n.s., $p_{\\mathrm{Holm}} \\geq 0.05$)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG_DIR / "fig3_clause_tornado_attribution.png", dpi=300)
    plt.close(fig)


def _plot_fig4_safety_lcc(main_rows: list[dict[str, Any]]) -> None:
    if not main_rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=300)
    stds = ["JTG_LIMIT", "JTG_GENERAL", "AASHTO_MIN"]
    x_c = np.arange(3)
    w = 0.24

    # (a) Truck speed drop & (b) Lamm Crit II
    for ax, mkey, ttl, ylbl, lines in (
        (
            axes[0, 0],
            "max_truck_speed_drop_kmh",
            r"(a) Heavy-Truck Speed Reduction $\Delta V_{\mathrm{trk}}$",
            r"Max Truck Speed Drop $\Delta V_{\mathrm{trk}}$ (km/h)",
            [(15.0, "15 km/h GOOD/FAIR"), (25.0, "25 km/h FAIR/POOR")],
        ),
        (
            axes[0, 1],
            "lamm_crit2_max_delta_v85_kmh",
            r"(b) Lamm Criterion II $|\Delta V_{85}|$",
            r"Max Adjacent $|\Delta V_{85}|$ (km/h)",
            [(10.0, "10 km/h GOOD/FAIR"), (20.0, "20 km/h FAIR/POOR")],
        ),
    ):
        for s_i, std in enumerate(stds):
            meds, elo, ehi = [], [], []
            for cidx in (0, 1, 2):
                vals = [r[mkey] for r in main_rows if r["corridor_idx"] == cidx and r["regime_name"] == "REGIME_CN_BASE" and r["profile_name"] == std and r["is_feasible"]]
                q25, m, q75 = np.percentile(vals, [25.0, 50.0, 75.0]) if vals else (0, 0, 0)
                meds.append(float(m)); elo.append(float(m - q25)); ehi.append(float(q75 - m))
            ax.bar(
                x_c + (s_i - 1) * w, meds, width=w * 0.92, yerr=[elo, ehi], capsize=3.0,
                color=STD_COLORS[std], alpha=0.82, edgecolor="black", lw=0.6,
                label=std if ax is axes[0, 0] else None,
            )
        for yv, lb in lines:
            ax.axhline(yv, ls="--", lw=1.0, color="#444444", alpha=0.72, zorder=2)
            ax.text(
                2.40,
                yv + 0.45,
                lb,
                ha="left",
                va="bottom",
                fontsize=7.8,
                color="#222222",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 0.15},
                zorder=5,
            )
        ax.set_xlim(-0.50, 3.55)
        if ax is axes[0, 0]:
            ax.set_ylim(0.0, max(44.0, ax.get_ylim()[1] + 2.0))
        else:
            ax.set_ylim(0.0, max(24.0, ax.get_ylim()[1] + 2.0))
        ax.set_xticks(x_c)
        ax.set_xticklabels(["Corridor A", "Corridor B", "Corridor C"], fontsize=9.2)
        ax.set_ylabel(ylbl, fontsize=9.8)
        ax.set_title(ttl, fontsize=10.6, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.28)

    # (c) & (d): Social LCC crossover across AADT (10k, 20k, 35k) with IQR bands
    aadts = np.array([10.0, 20.0, 35.0], dtype=np.float64)
    aadt_keys = ["lcc_10k", "lcc_20k", "lcc_35k"]
    lcc_series_by_corr: dict[int, dict[str, np.ndarray]] = {}
    for ax, cidx, ttl in (
        (axes[1, 0], 1, "(c) Corridor B: 30-Yr Social LCC vs. AADT"),
        (axes[1, 1], 2, "(d) Corridor C: 30-Yr Social LCC vs. AADT"),
    ):
        lcc_series_by_corr[cidx] = {}
        for std in stds:
            meds, q25s, q75s = [], [], []
            for ak in aadt_keys:
                vals = [r[ak]["social_musd"] for r in main_rows if r["corridor_idx"] == cidx and r["regime_name"] == "REGIME_CN_BASE" and r["profile_name"] == std and r["is_feasible"]]
                if vals:
                    q25, m, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                else:
                    q25, m, q75 = math.nan, math.nan, math.nan
                meds.append(float(m)); q25s.append(float(q25)); q75s.append(float(q75))
            arr_m = np.asarray(meds, dtype=np.float64)
            lcc_series_by_corr[cidx][std] = arr_m
            ls = "-" if std == "JTG_LIMIT" else ("--" if std == "AASHTO_MIN" else ":")
            ax.fill_between(aadts, q25s, q75s, color=STD_COLORS[std], alpha=0.14)
            ax.plot(aadts, arr_m, marker="o", lw=2.2, ls=ls, color=STD_COLORS[std], label=std)
        ax.set_xticks(aadts)
        ax.set_xticklabels(["10,000 vpd", "20,000 vpd", "35,000 vpd"], fontsize=9.2)
        ax.set_ylabel("30-Year Discounted Social LCC ($M USD)", fontsize=9.8)
        ax.set_title(ttl, fontsize=10.6, fontweight="bold")
        ax.grid(True, alpha=0.28)

        if cidx == 1:
            ax.set_ylim(top=2360.0)
            ax_ins = ax.inset_axes([0.10, 0.59, 0.44, 0.34])
            aas_arr = lcc_series_by_corr[1]["AASHTO_MIN"]
            for std, ls in (("JTG_LIMIT", "-"), ("JTG_GENERAL", ":")):
                diff_arr = lcc_series_by_corr[1][std] - aas_arr
                ax_ins.plot(aadts, diff_arr, marker="o", ms=4.2, lw=1.7, ls=ls, color=STD_COLORS[std])
            ax_ins.axhline(0.0, color="#333333", ls="--", lw=0.9)
            ax_ins.axvline(20.0, color="#666666", ls=":", lw=0.9)
            ax_ins.annotate(
                "Crossover\n~20k vpd",
                xy=(20.0, 0.0),
                xytext=(21.8, 22.0),
                fontsize=7.3,
                fontweight="bold",
                color="#222222",
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#444444"},
            )
            ax_ins.set_title(r"$\Delta$Social LCC (JTG − AASHTO)", fontsize=7.8, fontweight="bold")
            ax_ins.set_xticks([10, 20, 35])
            ax_ins.set_xticklabels(["10k", "20k", "35k"], fontsize=7.2)
            ax_ins.set_ylim(-100.0, 68.0)
            ax_ins.tick_params(axis="y", labelsize=7.2)
            ax_ins.set_ylabel("$M", fontsize=7.4)
            ax_ins.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10.0, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG_DIR / "fig4_safety_lcc_aadt_crossover.png", dpi=300)
    plt.close(fig)


def _plot_fig5_osm_and_sens(
    main_rows: list[dict[str, Any]],
    osm_off_rows: list[dict[str, Any]],
    sens_rows: list[dict[str, Any]],
) -> None:
    if not osm_off_rows and not sens_rows:
        return
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=300)

    if osm_off_rows and main_rows:
        x_c = np.arange(3)
        w = 0.19
        series = [
            ("JTG_LIMIT (OSM-On)", True, "JTG_LIMIT", "#D55E00", ""),
            ("JTG_LIMIT (DEM-Only)", False, "JTG_LIMIT", "#E69F00", "//"),
            ("AASHTO_MIN (OSM-On)", True, "AASHTO_MIN", "#0072B2", ""),
            ("AASHTO_MIN (DEM-Only)", False, "AASHTO_MIN", "#56B4E9", "//"),
        ]
        for idx_s, (lbl, use_osm, std, col, hatch) in enumerate(series):
            src = main_rows if use_osm else osm_off_rows
            meds, elo, ehi = [], [], []
            for cidx in (0, 1, 2):
                vals = [
                    r["total_cost_musd"] for r in src
                    if r["corridor_idx"] == cidx and r["regime_name"] == "REGIME_CN_BASE"
                    and r["profile_name"] == std and r["is_feasible"] and r["seed"] < 10
                ]
                if vals:
                    q25, m, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                else:
                    q25, m, q75 = 0.0, 0.0, 0.0
                meds.append(float(m)); elo.append(float(m - q25)); ehi.append(float(q75 - m))
            ax1.bar(
                x_c + (idx_s - 1.5) * w, meds, width=w * 0.92, yerr=[elo, ehi], capsize=2.8,
                color=col, hatch=hatch, edgecolor="black", lw=0.6, alpha=0.85, label=lbl,
            )
        ax1.set_xticks(x_c)
        ax1.set_xticklabels(["Corridor A\n(Hills)", "Corridor B\n(Mountain)", "Corridor C\n(Canyon)"], fontsize=9.0)
        ax1.set_ylabel("Construction CAPEX ($M USD)", fontsize=9.8)
        ax1.set_title("(a) Spatial De-Confounding (OSM-On vs. DEM-Only, n=10)", fontsize=10.2, fontweight="bold")
        ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.94)
        ax1.grid(True, axis="y", alpha=0.28)

    if sens_rows:
        tags_b = ["struct_minus30", "struct_plus30", "earth_minus30", "earth_plus30", "alpine_emax6"]
        lbls_b = ["Struct\n-30%", "Struct\n+30%", "Earth\n-30%", "Earth\n+30%", "Alpine\n" + r"$e_{\max}=6\%$"]
        x_b = np.arange(len(tags_b))
        w2 = 0.34
        for idx_p, (std, col) in enumerate((("JTG_LIMIT", "#D55E00"), ("AASHTO_MIN", "#0072B2"))):
            meds, elo, ehi = [], [], []
            for tg in tags_b:
                vals = [r["total_cost_musd"] for r in sens_rows if r["corridor_idx"] == 1 and r["sensitivity_tag"] == tg and r["profile_name"] == std and r["is_feasible"]]
                if vals:
                    q25, m, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                else:
                    q25, m, q75 = 0.0, 0.0, 0.0
                meds.append(float(m)); elo.append(float(m - q25)); ehi.append(float(q75 - m))
            ax2.bar(x_b + (idx_p - 0.5) * w2, meds, width=w2 * 0.92, yerr=[elo, ehi], capsize=3.0, color=col, edgecolor="black", lw=0.6, alpha=0.84, label=std)
        ax2.set_xticks(x_b)
        ax2.set_xticklabels(lbls_b, fontsize=8.8)
        ax2.set_ylabel("Construction CAPEX ($M USD)", fontsize=9.8)
        ax2.set_title(r"(b) Corridor B Sensitivity ($\pm 30\%$ & $e_{\max}=6\%$, n=5)", fontsize=10.2, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.94)
        ax2.grid(True, axis="y", alpha=0.28)

        tags_c = ["struct_minus30", "struct_plus30", "earth_minus30", "earth_plus30"]
        lbls_c = ["Struct\n-30%", "Struct\n+30%", "Earth\n-30%", "Earth\n+30%"]
        x_c2 = np.arange(len(tags_c))
        for idx_p, (std, col) in enumerate((("JTG_LIMIT", "#D55E00"), ("AASHTO_MIN", "#0072B2"))):
            meds, elo, ehi = [], [], []
            for tg in tags_c:
                vals = [r["total_cost_musd"] for r in sens_rows if r["corridor_idx"] == 2 and r["sensitivity_tag"] == tg and r["profile_name"] == std and r["is_feasible"]]
                if vals:
                    q25, m, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
                else:
                    q25, m, q75 = 0.0, 0.0, 0.0
                meds.append(float(m)); elo.append(float(m - q25)); ehi.append(float(q75 - m))
            ax3.bar(x_c2 + (idx_p - 0.5) * w2, meds, width=w2 * 0.92, yerr=[elo, ehi], capsize=3.0, color=col, edgecolor="black", lw=0.6, alpha=0.84, label=std)
        ax3.set_xticks(x_c2)
        ax3.set_xticklabels(lbls_c, fontsize=8.8)
        ax3.set_ylabel("Construction CAPEX ($M USD)", fontsize=9.8)
        ax3.set_title(r"(c) Corridor C Sensitivity ($\pm 30\%$ Unit Costs, n=5)", fontsize=10.2, fontweight="bold")
        ax3.legend(loc="upper right", fontsize=8.2, framealpha=0.94)
        ax3.grid(True, axis="y", alpha=0.28)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_osm_deconfounding_and_sensitivity.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    analyze_all()
