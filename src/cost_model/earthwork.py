"""3-case cross-section earthwork (two-layer soil/bedrock geology), high-slope protection & mass-haul."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.geometry.alignment_3d import SampledAlignment3D
from src.standards.spec_loader import StandardProfile


@dataclass(frozen=True)
class EarthworkResult:
    """Earthwork volumes, mass-haul costs, high-slope protection costs, and ROW widths."""

    cut_volume_m3: float
    fill_volume_m3: float
    rock_cut_volume_m3: float
    earth_cut_volume_m3: float
    balanced_volume_m3: float
    net_imbalance_m3: float
    earthwork_cost_usd: float
    haul_cost_usd: float
    slope_protection_cost_usd: float
    high_fill_length_m: float
    high_cut_length_m: float
    footprint_widths_m: np.ndarray


def _solve_1d_mass_haul(
    stations_m: np.ndarray,
    surplus_m3: np.ndarray,
    deficit_m3: np.ndarray,
    free_haul_m: float,
    haul_rate_usd_per_m3_km: float,
    spoil_or_borrow_rate: float,
) -> tuple[float, float, float]:
    """Direction-symmetric minimum-distance 1D mass-haul pairing within economic haul distance."""
    sup_idx = np.flatnonzero(surplus_m3 > 1e-9)
    def_idx = np.flatnonzero(deficit_m3 > 1e-9)

    if len(sup_idx) == 0 or len(def_idx) == 0:
        unmatched_sup = float(np.sum(surplus_m3))
        unmatched_def = float(np.sum(deficit_m3))
        net_imbalance = abs(unmatched_sup - unmatched_def)
        return 0.0, net_imbalance, (unmatched_sup + unmatched_def) * spoil_or_borrow_rate

    sup_rem = surplus_m3[sup_idx].copy()
    def_rem = deficit_m3[def_idx].copy()
    s_sup = stations_m[sup_idx]
    s_def = stations_m[def_idx]
    s0 = float(stations_m[0]) if len(stations_m) > 0 else 0.0
    s1 = float(stations_m[-1]) if len(stations_m) > 0 else 0.0
    s_mid = 0.5 * (s0 + s1)

    # For dense corridors, aggregate into midpoint-centered deterministic 100 m bins (exact O->D / D->O symmetry)
    if len(sup_idx) * len(def_idx) > 4000:
        sup_bins: dict[int, list[float]] = {}
        for idx_s, vol_s in zip(s_sup, sup_rem):
            b_k = int(round((float(idx_s) - s_mid) / 100.0))
            entry = sup_bins.get(b_k)
            if entry is None:
                sup_bins[b_k] = [float(vol_s), float(idx_s) * float(vol_s)]
            else:
                entry[0] += float(vol_s)
                entry[1] += float(idx_s) * float(vol_s)
        def_bins: dict[int, list[float]] = {}
        for idx_d, vol_d in zip(s_def, def_rem):
            b_k = int(round((float(idx_d) - s_mid) / 100.0))
            entry = def_bins.get(b_k)
            if entry is None:
                def_bins[b_k] = [float(vol_d), float(idx_d) * float(vol_d)]
            else:
                entry[0] += float(vol_d)
                entry[1] += float(idx_d) * float(vol_d)
        s_sup = np.array([v[1] / v[0] for _, v in sorted(sup_bins.items())], dtype=np.float64)
        sup_rem = np.array([v[0] for _, v in sorted(sup_bins.items())], dtype=np.float64)
        s_def = np.array([v[1] / v[0] for _, v in sorted(def_bins.items())], dtype=np.float64)
        def_rem = np.array([v[0] for _, v in sorted(def_bins.items())], dtype=np.float64)

    max_haul_unit_fee = 2.0 * spoil_or_borrow_rate
    leh_m = free_haul_m + (max_haul_unit_fee / max(haul_rate_usd_per_m3_km, 1e-9)) * 1000.0

    dist_mat = np.abs(s_sup[:, None] - s_def[None, :])
    rows, cols = np.nonzero(dist_mat <= leh_m + 1e-6)

    haul_cost = 0.0
    matched_vol = 0.0
    rem_sup_tot = float(np.sum(sup_rem))
    rem_def_tot = float(np.sum(def_rem))
    if len(rows) > 0:
        dists = dist_mat[rows, cols]
        mid_x = 0.5 * (s_sup[rows] + s_def[cols])
        sym_mid = np.minimum(mid_x - s0, s1 - mid_x)
        # Lexicographic sort by (distance, boundary-symmetric midpoint) guarantees direction-reversal invariance
        order = np.lexsort((np.round(sym_mid, 6), np.round(dists, 6)))
        for idx_e in order:
            if rem_sup_tot <= 1e-9 or rem_def_tot <= 1e-9:
                break
            r = int(rows[idx_e])
            c = int(cols[idx_e])
            if sup_rem[r] <= 1e-9 or def_rem[c] <= 1e-9:
                continue
            vol = min(float(sup_rem[r]), float(def_rem[c]))
            d_m = float(dists[idx_e])
            unit_haul = haul_rate_usd_per_m3_km * max(0.0, d_m - free_haul_m) / 1000.0
            haul_cost += vol * unit_haul
            matched_vol += vol
            sup_rem[r] -= vol
            def_rem[c] -= vol
            rem_sup_tot -= vol
            rem_def_tot -= vol

    unmatched_surplus = float(np.sum(sup_rem))
    unmatched_deficit = float(np.sum(def_rem))
    net_imbalance = abs(unmatched_surplus - unmatched_deficit)
    imbalance_cost = (unmatched_surplus + unmatched_deficit) * spoil_or_borrow_rate
    return matched_vol, net_imbalance, haul_cost + imbalance_cost


def compute_earthwork_and_haul(
    sampled: SampledAlignment3D,
    structure_labels: list[str],
    ds_weights: np.ndarray,
    profile: StandardProfile,
    regime: dict[str, Any],
    triggers: dict[str, Any],
    use_recoverable_foreslope: bool = False,
    soil_depth_scale: float = 1.0,
) -> EarthworkResult:
    """Compute vectorized 3-case cross-section volumes with two-layer overburden/bedrock split."""
    n = len(sampled.s)
    sub_mask = np.asarray([lbl == "SUBGRADE" for lbl in structure_labels], dtype=bool)
    br_mask = np.asarray([lbl == "BRIDGE" for lbl in structure_labels], dtype=bool)

    g1 = profile.group("G1")
    b = 0.5 * float(g1["subgrade_width_m"])
    W = 2.0 * b
    m_f = float(g1["fill_slope_ratio"])
    if use_recoverable_foreslope and g1.get("aashto_recoverable_foreslope_sensitivity"):
        m_f = float(g1["aashto_recoverable_foreslope_sensitivity"])

    m_c_rock = float(g1["cut_slope_rock_ratio"])
    m_c_soil = float(g1["cut_slope_soil_ratio"])

    h = np.nan_to_num(sampled.dz, nan=0.0)  # + fill, - cut (sanitize OOB NaNs for finite base costing)
    cross_slope = np.nan_to_num(sampled.terrain_cross_slope, nan=0.0)
    k_raw = np.minimum(cross_slope, 2.14)  # Cap only near-vertical (>65 deg) cliffs

    # Two-layer overburden-soil / underlying-bedrock thickness model
    soil_flat = float(triggers.get("overburden_soil_flat_m", 4.5))
    soil_steep = float(triggers.get("overburden_soil_steep_m", 1.5))
    d_soil = np.clip(soil_flat - 6.0 * cross_slope, soil_steep, soil_flat) * soil_depth_scale

    # Determine effective cut depth cleanly and continuously at h = -k_raw * b
    pure_fill = sub_mask & (h >= k_raw * b)
    pure_cut = sub_mask & (h <= -k_raw * b)
    side_hill = sub_mask & (~pure_fill) & (~pure_cut)

    c_eff = np.zeros(n, dtype=np.float64)
    c_eff[pure_cut] = -h[pure_cut]
    c_eff[side_hill] = 0.5 * (k_raw[side_hill] * b - h[side_hill])

    c_rock = np.maximum(0.0, c_eff - d_soil)
    m_ref = 0.5 * (m_c_rock + m_c_soil)
    f_rock = np.where(
        c_eff > d_soil,
        ((W + m_ref * c_rock) * c_rock) / np.maximum((W + m_ref * c_eff) * c_eff, 1e-9),
        0.0,
    )
    f_rock = np.clip(f_rock, 0.0, 1.0)
    m_c = f_rock * m_c_rock + (1.0 - f_rock) * m_c_soil

    # Decouple fill vs. cut slope clamping; trigger retaining wall when downhill fill cannot catch steep hillside
    km_fill_limit = float(triggers.get("steep_sideslope_retaining_km_limit", 0.80))
    k_fill_safe = np.minimum(k_raw, km_fill_limit / max(m_f, 0.5))
    k_cut_safe = np.minimum(k_raw, 0.85 / np.maximum(m_c, 0.5))

    a_fill = np.zeros(n, dtype=np.float64)
    a_cut = np.zeros(n, dtype=np.float64)
    d_left = np.zeros(n, dtype=np.float64)
    d_right = np.zeros(n, dtype=np.float64)
    max_fill_toe = np.zeros(n, dtype=np.float64)
    max_cut_crest = np.zeros(n, dtype=np.float64)
    fill_face_len = np.zeros(n, dtype=np.float64)
    cut_face_len = np.zeros(n, dtype=np.float64)
    ret_wall_area = np.zeros(n, dtype=np.float64)

    # Case 1: Pure Fill
    if np.any(pure_fill):
        hp = h[pure_fill]
        kpf = k_fill_safe[pure_fill]
        kr = k_raw[pure_fill]
        h_L = hp + kr * b
        h_R = hp - kr * b
        wall_L = (kr * m_f) >= km_fill_limit
        dL_slope = h_L * m_f / np.maximum(1.0 - kpf * m_f, 0.15)
        dL = np.where(wall_L, 0.25 * h_L, dL_slope)
        dR = h_R * m_f / (1.0 + kpf * m_f)
        a_fill[pure_fill] = 2.0 * b * hp + 0.5 * h_L * dL + 0.5 * h_R * dR
        d_left[pure_fill] = dL
        d_right[pure_fill] = dR
        h_toe_L = np.where(wall_L, h_L, h_L + kpf * dL)
        h_toe_R = np.maximum(0.0, h_R - kpf * dR)
        max_fill_toe[pure_fill] = np.maximum(h_toe_L, h_toe_R)
        fill_face_len[pure_fill] = np.where(wall_L, 0.0, np.hypot(h_toe_L, dL)) + np.hypot(h_toe_R, dR)
        ret_wall_area[pure_fill] = np.where(wall_L, h_L, 0.0)

    # Case 2: Pure Cut
    if np.any(pure_cut):
        cp = -h[pure_cut]
        kp = k_cut_safe[pure_cut]
        kr = k_raw[pure_cut]
        mcp = m_c[pure_cut]
        c_L = cp + kr * b
        c_R = np.maximum(0.0, cp - kr * b)
        dL = c_L * mcp / np.maximum(1.0 - kp * mcp, 0.15)
        dR = c_R * mcp / (1.0 + kp * mcp)
        a_cut[pure_cut] = 2.0 * b * cp + 0.5 * c_L * dL + 0.5 * c_R * dR
        d_left[pure_cut] = dL
        d_right[pure_cut] = dR
        h_crest_L = c_L + kp * dL
        h_crest_R = np.maximum(0.0, c_R - kp * dR)
        max_cut_crest[pure_cut] = np.maximum(h_crest_L, h_crest_R)
        cut_face_len[pure_cut] = np.hypot(h_crest_L, dL) + np.hypot(h_crest_R, dR)

    # Case 3: Side-Hill Cut-and-Fill (|h| < k_raw * b)
    if np.any(side_hill):
        hs = h[side_hill]
        kr = k_raw[side_hill]
        ksf = k_fill_safe[side_hill]
        ksc = k_cut_safe[side_hill]
        mcs = m_c[side_hill]
        y0 = hs / np.where(kr > 1e-9, kr, 1.0)
        w_f = b + y0
        w_c = b - y0
        h_L = hs + kr * b
        c_R = kr * b - hs
        wall_L = (kr * m_f) >= km_fill_limit
        dL_slope = h_L * m_f / np.maximum(1.0 - ksf * m_f, 0.15)
        dL = np.where(wall_L, 0.25 * h_L, dL_slope)
        dR = c_R * mcs / np.maximum(1.0 - ksc * mcs, 0.15)
        a_fill[side_hill] = 0.5 * h_L * (w_f + dL)
        a_cut[side_hill] = 0.5 * c_R * (w_c + dR)
        d_left[side_hill] = dL
        d_right[side_hill] = dR
        h_toe_L = np.where(wall_L, h_L, h_L + ksf * dL)
        h_crest_R = c_R + ksc * dR
        max_fill_toe[side_hill] = h_toe_L
        max_cut_crest[side_hill] = h_crest_R
        fill_face_len[side_hill] = np.where(wall_L, 0.0, np.hypot(h_toe_L, dL))
        cut_face_len[side_hill] = np.hypot(h_crest_R, dR)
        ret_wall_area[side_hill] = np.where(wall_L, h_L, 0.0)

    cut_v = a_cut * ds_weights
    fill_v = a_fill * ds_weights
    rock_cut_v = cut_v * f_rock
    earth_cut_v = cut_v - rock_cut_v

    total_cut = float(np.sum(cut_v))
    total_fill = float(np.sum(fill_v))
    total_rock_cut = float(np.sum(rock_cut_v))
    total_earth_cut = float(np.sum(earth_cut_v))

    earthwork_cost = (
        total_earth_cut * float(regime["earth_cut_usd_per_m3"])
        + total_rock_cut * float(regime["rock_cut_usd_per_m3"])
        + total_fill * float(regime["fill_compaction_usd_per_m3"])
    )

    high_fill_thresh = float(triggers["high_fill_slope_protection_threshold_m"])
    high_cut_thresh = float(triggers["high_cut_slope_protection_threshold_m"])
    high_fill_mask = sub_mask & (max_fill_toe >= high_fill_thresh - 1e-9)
    high_cut_mask = sub_mask & (max_cut_crest >= high_cut_thresh - 1e-9)

    protected_area = np.sum(
        np.where(high_fill_mask, fill_face_len, 0.0) * ds_weights
        + np.where(high_cut_mask, cut_face_len, 0.0) * ds_weights
    )
    ret_wall_rate = float(regime.get("retaining_wall_usd_per_m2_face", 280.0))
    ret_wall_cost = float(np.sum(ret_wall_area * ds_weights)) * ret_wall_rate
    slope_prot_cost = float(protected_area) * float(regime["slope_protection_usd_per_m2"]) + ret_wall_cost

    soil_shrink = float(triggers.get("soil_shrinkage_factor", 0.90))
    rock_swell = float(triggers.get("rock_swell_factor", 1.15))
    usable_cut_v = earth_cut_v * soil_shrink + rock_cut_v * rock_swell

    local_bal = np.minimum(usable_cut_v, fill_v)
    surplus = usable_cut_v - local_bal
    deficit = fill_v - local_bal
    long_matched, net_imbalance, haul_cost = _solve_1d_mass_haul(
        sampled.s,
        surplus,
        deficit,
        free_haul_m=float(triggers["free_haul_distance_m"]),
        haul_rate_usd_per_m3_km=float(regime["haul_incremental_usd_per_m3_km"]),
        spoil_or_borrow_rate=float(regime["spoil_or_borrow_usd_per_m3"]),
    )

    footprint_widths = np.zeros(n, dtype=np.float64)
    footprint_widths[sub_mask] = 2.0 * b + d_left[sub_mask] + d_right[sub_mask]
    footprint_widths[br_mask] = float(g1["bridge_deck_width_m"])

    return EarthworkResult(
        cut_volume_m3=total_cut,
        fill_volume_m3=total_fill,
        rock_cut_volume_m3=total_rock_cut,
        earth_cut_volume_m3=total_earth_cut,
        balanced_volume_m3=float(np.sum(local_bal)) + long_matched,
        net_imbalance_m3=net_imbalance,
        earthwork_cost_usd=earthwork_cost,
        haul_cost_usd=haul_cost,
        slope_protection_cost_usd=slope_prot_cost,
        high_fill_length_m=float(np.sum(ds_weights[high_fill_mask])),
        high_cut_length_m=float(np.sum(ds_weights[high_cut_mask])),
        footprint_widths_m=footprint_widths,
    )
