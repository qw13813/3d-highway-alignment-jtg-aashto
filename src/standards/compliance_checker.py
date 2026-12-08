"""Full clause-level geometric compliance checker for JTG D20-2017 & AASHTO Green Book (2018)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from src.geometry.alignment_3d import SampledAlignment3D
from src.geometry.horizontal import HorizontalAlignment
from src.geometry.vertical import VerticalAlignment

from .spec_loader import (
    ALL_GROUPS,
    StandardProfile,
    _interpolate_table_8_3_5,
    aashto_min_spiral_length,
    check_jtg_table_8_3_5_downhill,
    check_tunnel_grade,
    min_superelevation_runoff_and_runout_m,
)


@dataclass(frozen=True)
class ComplianceReport:
    """Structured compliance check result across clause groups `G2`..`G6`."""

    profile_name: str
    is_feasible: bool
    total_violation: float
    violations_by_group: dict[str, list[str]]
    penalty_by_group: dict[str, float]


def _interp_max_grade_length(abs_grade_pct: float, table: dict[str, float]) -> float | None:
    """Linearly interpolate maximum grade length for JTG Table 8.3.2."""
    if not table:
        return None
    pts = sorted((float(k), float(v)) for k, v in table.items())
    if abs_grade_pct < pts[0][0]:
        return None
    if abs_grade_pct >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        g0, l0 = pts[i]
        g1, l1 = pts[i + 1]
        if g0 <= abs_grade_pct <= g1:
            ratio = (abs_grade_pct - g0) / (g1 - g0) if g1 > g0 else 0.0
            return l0 + ratio * (l1 - l0)
    return pts[-1][1]


def _contiguous_runs(labels: Sequence[str], target: str) -> list[tuple[int, int]]:
    """Return inclusive `(start_idx, end_idx)` index spans where `labels[i] == target`."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, val in enumerate(labels):
        if val == target and start is None:
            start = idx
        elif val != target and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(labels) - 1))
    return runs


def _station_weights(stations_m: np.ndarray) -> np.ndarray:
    """Voronoi cell lengths along discretized stations summing exactly to total length."""
    n = len(stations_m)
    w = np.zeros(n, dtype=np.float64)
    if n < 2:
        return w
    diffs = np.diff(stations_m)
    w[0] = 0.5 * diffs[0]
    w[-1] = 0.5 * diffs[-1]
    if n > 2:
        w[1:-1] = 0.5 * (diffs[:-1] + diffs[1:])
    return w


def check_alignment_compliance(
    h_align: HorizontalAlignment,
    v_align: VerticalAlignment,
    profile: StandardProfile,
    sampled_3d: SampledAlignment3D | None = None,
    structure_labels: Sequence[str] | None = None,
) -> ComplianceReport:
    """Verify 3D alignment against clause groups `G2`..`G6` of `profile`."""
    violations: dict[str, list[str]] = {g: [] for g in ALL_GROUPS}
    penalties: dict[str, float] = {g: 0.0 for g in ALL_GROUPS}

    def _add(group: str, penalty: float, msg: str) -> None:
        violations[group].append(msg)
        penalties[group] += max(0.0, float(penalty))

    # --- G2: Horizontal curves, spirals, and small-deflection lengths ---
    g2 = profile.group("G2")
    if not h_align.is_geometrically_valid:
        for err in h_align.geometry_errors:
            _add("G2", 1.0, f"Horizontal geometry invalid: {err}")

    r_min = float(g2["min_radius_m"])
    r_no_sup = float(g2["no_superelevation_radius_m"])
    lc_min = float(g2["min_curve_length_m"])
    spiral_mandatory = bool(g2["spiral_mandatory"])
    ls_min_cfg = float(g2["min_spiral_length_m"])
    enforce_sup = bool(g2.get("enforce_superelevation_runoff", False))
    small_rule: dict[str, Any] = g2.get("small_deflection_rule") or {}

    for cv in h_align.curves:
        if cv.delta_deg > 105.0 + 1e-6:
            _add(
                "G2",
                (cv.delta_deg - 105.0) / 30.0,
                f"Curve {cv.index}: deflection {cv.delta_deg:.1f} deg > 105.0 deg (unrealistic mainline hairpin U-turn)",
            )
        if cv.radius_m < r_min - 1e-6:
            _add("G2", (r_min - cv.radius_m) / r_min, f"Curve {cv.index}: R={cv.radius_m:.1f} m < R_min={r_min:.1f} m")

        # Small-deflection rule overrides general min curve length when delta is small
        req_curve_len = lc_min
        if "threshold_deg" in small_rule and cv.delta_deg <= float(small_rule["threshold_deg"]) + 1e-9:
            num = float(small_rule.get("formula_numerator") or 0.0)
            req_curve_len = float(small_rule["min_length_m"])
            if num > 0.0:
                eff_deg = max(cv.delta_deg, float(small_rule["clamp_min_deg"]))
                req_curve_len = max(req_curve_len, num / eff_deg)
        elif "base_deg" in small_rule and cv.delta_deg <= float(small_rule["base_deg"]) + 1e-9:
            req_curve_len = max(
                float(small_rule["min_length_m"]),
                float(small_rule["base_length_m"])
                + float(small_rule["increment_per_deg_m"]) * (float(small_rule["base_deg"]) - cv.delta_deg),
            )

        if cv.total_curve_len_m < req_curve_len - 1e-6:
            _add(
                "G2",
                (req_curve_len - cv.total_curve_len_m) / req_curve_len,
                f"Curve {cv.index}: L_curve={cv.total_curve_len_m:.1f} m < min {req_curve_len:.1f} m (delta={cv.delta_deg:.2f} deg)",
            )

        if spiral_mandatory and cv.radius_m < r_no_sup - 1e-6:
            req_ls = ls_min_cfg
            if enforce_sup:
                l_r, _ = min_superelevation_runoff_and_runout_m(cv.radius_m, profile)
                req_ls = max(req_ls, l_r)
            if cv.spiral_len_m < req_ls - 1e-6:
                _add(
                    "G2",
                    (req_ls - cv.spiral_len_m) / req_ls,
                    f"Curve {cv.index}: mandatory spiral Ls={cv.spiral_len_m:.1f} m < {req_ls:.1f} m",
                )
        elif spiral_mandatory and cv.spiral_len_m > 1e-6 and cv.spiral_len_m < ls_min_cfg - 1e-6:
            _add(
                "G2",
                (ls_min_cfg - cv.spiral_len_m) / ls_min_cfg,
                f"Curve {cv.index}: spiral Ls={cv.spiral_len_m:.1f} m < min {ls_min_cfg:.1f} m",
            )
        elif not spiral_mandatory and cv.spiral_len_m > 1e-6:
            p_min = float(g2.get("aashto_spiral_p_min_m") or 0.20)
            c_val = float(g2.get("aashto_spiral_C_m_s3") or 1.2)
            req_ls = aashto_min_spiral_length(cv.radius_m, speed_kmh=80.0, p_min=p_min, C=c_val)
            if cv.spiral_len_m < req_ls - 1e-6:
                _add(
                    "G2",
                    (req_ls - cv.spiral_len_m) / req_ls,
                    f"Curve {cv.index}: optional spiral Ls={cv.spiral_len_m:.1f} m < AASHTO min {req_ls:.1f} m",
                )

    # --- G3: Inter-curve tangent lengths (6V / 2V / AASHTO superelevation transition) ---
    g3 = profile.group("G3")
    min_same_tan = g3.get("min_same_dir_tangent_m")
    min_rev_tan = g3.get("min_reverse_dir_tangent_m")

    for tan in h_align.tangents:
        if not tan.is_between_curves:
            continue
        if tan.adjacent_same_direction is True and min_same_tan is not None:
            req = float(min_same_tan)
            if tan.length_m < req - 1e-6:
                _add(
                    "G3",
                    (req - tan.length_m) / req,
                    f"Tangent {tan.index} (same-dir): length {tan.length_m:.1f} m < {req:.1f} m (6V)",
                )
        elif tan.adjacent_same_direction is False:
            c_prev = h_align.curves[tan.index - 1]
            c_next = h_align.curves[tan.index]
            if min_rev_tan is not None:
                is_s_curve = (
                    tan.length_m <= 1e-3
                    and c_prev.spiral_len_m >= ls_min_cfg - 1e-6
                    and c_next.spiral_len_m >= ls_min_cfg - 1e-6
                )
                if is_s_curve:
                    a1 = math.sqrt(c_prev.radius_m * c_prev.spiral_len_m)
                    a2 = math.sqrt(c_next.radius_m * c_next.spiral_len_m)
                    a_ratio = max(a1 / max(a2, 1e-6), a2 / max(a1, 1e-6))
                    if a_ratio > 2.0 + 1e-6:
                        _add(
                            "G3",
                            (a_ratio - 2.0) / 2.0,
                            f"Tangent {tan.index} (S-curve): clothoid ratio A1/A2={a_ratio:.2f} > 2.0",
                        )
                elif tan.length_m < float(min_rev_tan) - 1e-6:
                    req = float(min_rev_tan)
                    _add(
                        "G3",
                        (req - tan.length_m) / req,
                        f"Tangent {tan.index} (reverse-dir): length {tan.length_m:.1f} m < {req:.1f} m (2V)",
                    )
            elif enforce_sup:
                l_r1, l_t1 = min_superelevation_runoff_and_runout_m(c_prev.radius_m, profile)
                l_r2, l_t2 = min_superelevation_runoff_and_runout_m(c_next.radius_m, profile)
                need1 = max(0.0, 0.67 * l_r1 + l_t1 - c_prev.spiral_len_m) if l_r1 > 0.0 else 0.0
                need2 = max(0.0, 0.67 * l_r2 + l_t2 - c_next.spiral_len_m) if l_r2 > 0.0 else 0.0
                req_sup = need1 + need2
                if req_sup > 1e-3 and tan.length_m < req_sup - 1e-6:
                    _add(
                        "G3",
                        (req_sup - tan.length_m) / req_sup,
                        f"Tangent {tan.index} (reverse sup transition): length {tan.length_m:.1f} m < req {req_sup:.1f} m",
                    )

    # --- G4: Longitudinal grades, grade lengths, continuous climb, and JTG Table 8.3.5 ---
    g4 = profile.group("G4")
    if not v_align.is_geometrically_valid:
        for err in v_align.geometry_errors:
            _add("G4", 1.0, f"Vertical geometry invalid: {err}")

    i_max = float(g4["max_grade_pct"])
    lg_min = g4.get("min_grade_length_m")
    hard_max_len = bool(g4.get("is_max_grade_length_hard_constraint", False))
    grade_len_table = g4.get("max_grade_length_table_m") or {}
    relief_max_g = g4.get("relief_grade_max_pct")
    relief_min_l = g4.get("relief_grade_min_length_m")

    for seg in v_align.grade_segments:
        abs_g = abs(seg.grade_pct)
        if abs_g > i_max + 1e-9:
            _add(
                "G4",
                (abs_g - i_max) / i_max,
                f"Grade seg {seg.index}: |g|={abs_g:.2f}% > i_max={i_max:.2f}%",
            )
        if lg_min is not None and seg.length_m < float(lg_min) - 1e-6:
            req_l = float(lg_min)
            _add(
                "G4",
                (req_l - seg.length_m) / req_l,
                f"Grade seg {seg.index}: length {seg.length_m:.1f} m < L_g,min={req_l:.1f} m",
            )
        if hard_max_len:
            max_l = _interp_max_grade_length(abs_g, grade_len_table)
            if max_l is not None and seg.length_m > max_l + 1e-6:
                _add(
                    "G4",
                    (seg.length_m - max_l) / max_l,
                    f"Grade seg {seg.index}: |g|={abs_g:.2f}% length {seg.length_m:.1f} m > Table 8.3.2 limit {max_l:.1f} m",
                )

    # Symmetric two-way continuous steep climb relief-grade rule (JTG Sec. 8.3.3)
    if hard_max_len and relief_max_g is not None and relief_min_l is not None:
        r_g = float(relief_max_g)
        r_l = float(relief_min_l)
        steep_thresh = 3.0
        base_segs = v_align.grade_segments
        for dir_label, seg_iter in (("O->D", base_segs), ("D->O", list(reversed(base_segs)))):
            dir_sign = 1.0 if dir_label == "O->D" else -1.0
            idx = 0
            while idx < len(seg_iter):
                g_dir = dir_sign * seg_iter[idx].grade_pct
                if g_dir > steep_thresh + 1e-9:
                    run_len = seg_iter[idx].length_m
                    j = idx + 1
                    while j < len(seg_iter) and (dir_sign * seg_iter[j].grade_pct) > 0.0:
                        g_j = dir_sign * seg_iter[j].grade_pct
                        if g_j <= r_g + 1e-9 and seg_iter[j].length_m > r_l + 1e-6:
                            break
                        run_len += seg_iter[j].length_m
                        j += 1
                    if j - idx > 1:
                        cum_ratio = 0.0
                        for k in range(idx, j):
                            g_k = dir_sign * seg_iter[k].grade_pct
                            max_k = _interp_max_grade_length(g_k, grade_len_table)
                            cum_ratio += seg_iter[k].length_m / (max_k if max_k is not None else 1100.0)
                        if cum_ratio > 1.0 + 1e-6:
                            _add(
                                "G4",
                                cum_ratio - 1.0,
                                f"Continuous {dir_label} climb segs {seg_iter[idx].index}..{seg_iter[j-1].index} "
                                f"lack relief (<=3%, >200m): sum(L/Lmax)={cum_ratio:.2f} > 1.0",
                            )
                    idx = j
                else:
                    idx += 1

    # Symmetric two-way continuous steep downhill check (JTG Table 8.3.5, anti-dilution sub-run scan)
    limits_835 = g4.get("jtg_table_8_3_5_downhill_limits") or []
    if limits_835:
        unconstrained_below = float(g4.get("downhill_unconstrained_below_pct") or 2.5)
        base_segs = v_align.grade_segments
        for dir_label, seg_iter in (("O->D", base_segs), ("D->O", list(reversed(base_segs)))):
            dir_sign = 1.0 if dir_label == "O->D" else -1.0
            idx = 0
            while idx < len(seg_iter):
                if dir_sign * seg_iter[idx].grade_pct < -1e-6:
                    j_end = idx
                    while j_end < len(seg_iter) and dir_sign * seg_iter[j_end].grade_pct < -1e-6:
                        j_end += 1
                    worst_pen = 0.0
                    worst_msg = ""
                    worst_span = (seg_iter[idx].index, seg_iter[j_end - 1].index)
                    for a in range(idx, j_end):
                        sub_len = 0.0
                        sub_drop = 0.0
                        for b in range(a, j_end):
                            sub_len += seg_iter[b].length_m
                            sub_drop += -(dir_sign * seg_iter[b].delta_h_m)
                            avg_down = (sub_drop / sub_len * 100.0) if sub_len > 0.0 else 0.0
                            if avg_down < unconstrained_below:
                                continue
                            len_km = sub_len / 1000.0
                            max_len_km, max_dh_m = _interpolate_table_8_3_5(avg_down, limits_835)
                            pen_sub = max(0.0, (len_km - max_len_km) / max_len_km) + max(
                                0.0, (sub_drop - max_dh_m) / max_dh_m
                            )
                            if avg_down > i_max + 1e-9:
                                pen_sub += (avg_down - i_max) / i_max
                            if pen_sub > worst_pen + 1e-9:
                                worst_pen = pen_sub
                                worst_span = (seg_iter[a].index, seg_iter[b].index)
                                _, worst_msg = check_jtg_table_8_3_5_downhill(
                                    avg_down, len_km, sub_drop, profile
                                )
                    if worst_pen > 1e-9:
                        _add(
                            "G4",
                            worst_pen,
                            f"{dir_label} downhill sub-run segs {worst_span[0]}..{worst_span[1]}: {worst_msg}",
                        )
                    idx = j_end
                else:
                    idx += 1

    # --- G5: Vertical curve K-values and minimum lengths ---
    g5 = profile.group("G5")
    k_crest_min = float(g5["min_crest_K"])
    k_sag_min = float(g5["min_sag_K"])
    lv_min = float(g5["min_vertical_curve_length_m"])
    min_a_lv = float(g5.get("min_grade_change_for_lv_pct", 0.5))
    k_drain_max = g5.get("max_drainage_K")

    for vcv in v_align.curves:
        if vcv.grade_change_pct <= 1e-6:
            continue
        if vcv.curve_type == "CREST" and vcv.k_value_m_per_pct < k_crest_min - 1e-6:
            _add(
                "G5",
                (k_crest_min - vcv.k_value_m_per_pct) / k_crest_min,
                f"PVI {vcv.index}: crest K={vcv.k_value_m_per_pct:.1f} < K_crest,min={k_crest_min:.1f}",
            )
        elif vcv.curve_type == "SAG" and vcv.k_value_m_per_pct < k_sag_min - 1e-6:
            _add(
                "G5",
                (k_sag_min - vcv.k_value_m_per_pct) / k_sag_min,
                f"PVI {vcv.index}: sag K={vcv.k_value_m_per_pct:.1f} < K_sag,min={k_sag_min:.1f}",
            )
        if vcv.grade_change_pct >= min_a_lv and vcv.length_m < lv_min - 1e-6:
            _add(
                "G5",
                (lv_min - vcv.length_m) / lv_min,
                f"PVI {vcv.index}: vertical curve L_v={vcv.length_m:.1f} m < L_v,min={lv_min:.1f} m",
            )
        if k_drain_max is not None and vcv.k_value_m_per_pct > float(k_drain_max) + 1e-6:
            pass

    # --- G6: Tunnel / bridge grade rules, portal consistency, and H-V coordination ---
    g6 = profile.group("G6")
    if sampled_3d is not None and structure_labels is not None:
        if len(structure_labels) != len(sampled_3d.s):
            raise ValueError("structure_labels length must match sampled_3d.s length.")
        s_arr = sampled_3d.s
        ds_w = _station_weights(s_arr)
        portal_buf = float(g6.get("tunnel_portal_consistency_m") or 0.0)
        bridge_max_g = float(g6["bridge_max_grade_pct"])
        br_min_len = float(g6.get("bridge_grade_min_length_m", 30.0))
        tun_max_g = float(g6["tunnel_max_grade_pct"])
        tun_min_g = float(g6["tunnel_min_grade_pct"])
        tun_exempt_len = g6.get("tunnel_short_exempt_length_m")

        for s_idx, e_idx in _contiguous_runs(structure_labels, "TUNNEL"):
            s_start = float(s_arr[s_idx])
            s_end = float(s_arr[e_idx])
            tun_len = float(np.sum(ds_w[s_idx : e_idx + 1]))
            max_abs_g = float(np.max(np.abs(sampled_3d.grade_pct[s_idx : e_idx + 1])))
            ok_tun, msg_tun = check_tunnel_grade(max_abs_g, tun_len, profile)
            if not ok_tun:
                cap_g = float(g4["max_grade_pct"]) if (tun_exempt_len is not None and tun_len < float(tun_exempt_len)) else tun_max_g
                pen_t = max(0.05, (max_abs_g - cap_g) / max(cap_g, 0.1)) if max_abs_g > cap_g else 0.1
                _add("G6", pen_t, f"Tunnel [{s_start:.0f}-{s_end:.0f} m]: {msg_tun}")

            # Verify tunnel tangent grades meet minimum 0.3% drainage grade (unless < 100 m short exempt)
            if tun_exempt_len is None or tun_len >= float(tun_exempt_len) - 1e-6:
                for seg in v_align.grade_segments:
                    overlap = min(s_end, seg.end_station_m) - max(s_start, seg.start_station_m)
                    if overlap > 1.0 and abs(seg.grade_pct) < tun_min_g - 1e-6:
                        _add(
                            "G6",
                            (tun_min_g - abs(seg.grade_pct)) / max(tun_min_g, 0.1),
                            f"Tunnel [{s_start:.0f}-{s_end:.0f} m]: seg {seg.index} |g|={abs(seg.grade_pct):.2f}% < {tun_min_g:.2f}% drainage min",
                        )

            if portal_buf > 1e-6:
                for portal_s in (s_start, s_end):
                    for vcv in v_align.curves:
                        if vcv.grade_change_pct < 0.10:
                            continue
                        ov_lo = max(vcv.bvc_station_m, portal_s - portal_buf)
                        ov_hi = min(vcv.evc_station_m, portal_s + portal_buf)
                        if ov_hi > ov_lo + 1e-6:
                            _add(
                                "G6",
                                (ov_hi - ov_lo) / (2.0 * portal_buf),
                                f"Tunnel portal at {portal_s:.0f} m violates +/-{portal_buf:.1f} m with V-curve PVI {vcv.index} [{vcv.bvc_station_m:.1f}, {vcv.evc_station_m:.1f}]",
                            )
                    for hcv in h_align.curves:
                        def _dist_to_interval(s_pt: float, a: float, b: float) -> float:
                            lo_i, hi_i = (a, b) if a <= b else (b, a)
                            return max(0.0, lo_i - s_pt, s_pt - hi_i)

                        min_d = min(
                            _dist_to_interval(portal_s, hcv.ts_station_m, hcv.sc_station_m),
                            _dist_to_interval(portal_s, hcv.cs_station_m, hcv.st_station_m),
                        )
                        if min_d < portal_buf - 1e-6:
                            _add(
                                "G6",
                                (portal_buf - min_d) / portal_buf,
                                f"Tunnel portal at {portal_s:.0f} m violates +/-{portal_buf:.1f} m with H-curve {hcv.index} transition",
                            )

        for s_idx, e_idx in _contiguous_runs(structure_labels, "BRIDGE"):
            s_start = float(s_arr[s_idx])
            s_end = float(s_arr[e_idx])
            br_len = float(np.sum(ds_w[s_idx : e_idx + 1]))
            if br_len >= br_min_len - 1e-6:
                max_abs_g = float(np.max(np.abs(sampled_3d.grade_pct[s_idx : e_idx + 1])))
                if max_abs_g > bridge_max_g + 1e-9:
                    _add(
                        "G6",
                        (max_abs_g - bridge_max_g) / bridge_max_g,
                        f"Bridge [{s_start:.0f}-{s_end:.0f} m]: grade {max_abs_g:.2f}% > bridge_max_grade {bridge_max_g:.2f}%",
                    )

    # H-V coordination check: avoid sharp horizontal curve (R < 1.5 * R_min) inside crest/sag apex
    if g6.get("coord_avoid_sharp_hcurve_on_crest_sag", False):
        sharp_r_thresh = 1.5 * r_min
        for hcv in h_align.curves:
            if hcv.radius_m >= sharp_r_thresh:
                continue
            h_mid = 0.5 * (hcv.ts_station_m + hcv.st_station_m)
            for vcv in v_align.curves:
                if vcv.grade_change_pct < 0.10 or vcv.length_m <= 1e-6:
                    continue
                if vcv.curve_type in ("CREST", "SAG"):
                    apex_half = 0.25 * vcv.length_m
                    in_apex = (
                        abs(h_mid - vcv.pvi_station_m) <= apex_half
                        or abs(hcv.ts_station_m - vcv.pvi_station_m) <= apex_half
                        or abs(hcv.st_station_m - vcv.pvi_station_m) <= apex_half
                    )
                    if in_apex and hcv.total_curve_len_m < vcv.length_m:
                        _add(
                            "G6",
                            0.25 * (sharp_r_thresh - hcv.radius_m) / sharp_r_thresh,
                            f"H-V coordination warning: sharp H-curve {hcv.index} (R={hcv.radius_m:.0f} m) shorter than/inside {vcv.curve_type} {vcv.index}",
                        )

    total_violation = sum(penalties.values())
    is_feasible = all(len(v) == 0 for v in violations.values())
    return ComplianceReport(
        profile_name=profile.name,
        is_feasible=is_feasible,
        total_violation=total_violation,
        violations_by_group={k: v for k, v in violations.items() if v},
        penalty_by_group={k: v for k, v in penalties.items() if v > 0.0},
    )
