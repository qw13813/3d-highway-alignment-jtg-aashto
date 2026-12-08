"""Automated bridge/tunnel segmentation, hydrological abutment setback, and structure costing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.geometry.alignment_3d import SampledAlignment3D
from src.standards.spec_loader import StandardProfile


@dataclass(frozen=True)
class StructureSpan:
    """Contiguous bridge or tunnel segment along the alignment."""

    kind: str  # "BRIDGE" or "TUNNEL"
    start_idx: int
    end_idx: int
    start_station_m: float
    end_station_m: float
    length_m: float
    mean_height_or_depth_m: float
    cost_usd: float
    has_forced_crossing: bool


@dataclass(frozen=True)
class StructureSegmentation:
    """Segmented station labels and itemized structural quantities/costs."""

    labels: list[str]
    ds_weights_m: np.ndarray
    bridges: list[StructureSpan]
    tunnels: list[StructureSpan]
    bridge_length_m: float
    tunnel_length_m: float
    subgrade_length_m: float
    bridge_tunnel_ratio_pct: float
    bridge_cost_usd: float
    tunnel_cost_usd: float
    crossing_surcharge_usd: float
    clearance_violation: float
    n_water_crossings: int
    n_river_crossings: int
    n_culverts: int
    n_road_crossings: int
    n_rail_crossings: int


def compute_station_weights(s: np.ndarray) -> np.ndarray:
    """Trapezoidal Voronoi interval lengths summing exactly to `s[-1] - s[0]`."""
    n = len(s)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    w = np.empty(n, dtype=np.float64)
    w[0] = 0.5 * (s[1] - s[0])
    w[-1] = 0.5 * (s[-1] - s[-2])
    if n > 2:
        w[1:-1] = 0.5 * (s[2:] - s[:-2])
    return w


def _contiguous_runs(labels: list[str], target: str) -> list[tuple[int, int]]:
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


def _count_mask_events(mask: np.ndarray) -> int:
    count = 0
    in_run = False
    for flag in mask:
        if flag and not in_run:
            count += 1
            in_run = True
        elif not flag:
            in_run = False
    return count


def _merge_short_subgrade_gaps(
    labels: list[str],
    ds_weights: np.ndarray,
    structure_kind: str,
    max_gap_m: float,
    dz: np.ndarray | None = None,
) -> None:
    """Fill short SUBGRADE gaps strictly bracketed by two spans of `structure_kind`."""
    n = len(labels)
    idx = 0
    while idx < n:
        if labels[idx] == "SUBGRADE":
            start = idx
            while idx < n and labels[idx] == "SUBGRADE":
                idx += 1
            end = idx - 1
            left_ok = start > 0 and labels[start - 1] == structure_kind
            right_ok = end < n - 1 and labels[end + 1] == structure_kind
            if left_ok and right_ok:
                gap_len = float(np.sum(ds_weights[start : end + 1]))
                if gap_len < max_gap_m - 1e-6:
                    if structure_kind == "TUNNEL" and dz is not None and np.any(dz[start : end + 1] > 0.0):
                        continue
                    for k in range(start, end + 1):
                        labels[k] = structure_kind
        else:
            idx += 1


def _expand_river_abutment_setback(
    labels: list[str],
    stations_m: np.ndarray,
    major_river_mask: np.ndarray,
    setback_m: float,
) -> None:
    """Expand BRIDGE labels outward from each major river bank by `setback_m` (without overwriting TUNNEL)."""
    if setback_m <= 0.0:
        return
    n = len(labels)
    # Find contiguous runs where major river crosses on a BRIDGE
    river_bridge_mask = major_river_mask & np.asarray([lbl == "BRIDGE" for lbl in labels], dtype=bool)
    i = 0
    while i < n:
        if river_bridge_mask[i]:
            r_start = i
            while i < n and river_bridge_mask[i]:
                i += 1
            r_end = i - 1
            # Expand left bank
            s_left_target = float(stations_m[r_start]) - setback_m
            k = r_start - 1
            while k >= 0 and float(stations_m[k]) >= s_left_target - 1e-6:
                if labels[k] == "SUBGRADE":
                    labels[k] = "BRIDGE"
                k -= 1
            # Expand right bank
            s_right_target = float(stations_m[r_end]) + setback_m
            k = r_end + 1
            while k < n and float(stations_m[k]) <= s_right_target + 1e-6:
                if labels[k] == "SUBGRADE":
                    labels[k] = "BRIDGE"
                k += 1
        else:
            i += 1


def _enforce_min_length(
    labels: list[str],
    ds_weights: np.ndarray,
    forced_mask: np.ndarray,
    kind: str,
    min_length_m: float,
) -> None:
    """Expand forced short spans symmetrically into SUBGRADE to `min_length_m`; revert unforced short spans."""
    n = len(labels)
    for i0, i1 in _contiguous_runs(labels, kind):
        # Verify span wasn't already merged/altered by an earlier iteration
        if any(labels[k] != kind for k in range(i0, i1 + 1)):
            continue
        span_len = float(np.sum(ds_weights[i0 : i1 + 1]))
        if span_len >= min_length_m - 1e-6:
            continue
        has_forced = bool(np.any(forced_mask[i0 : i1 + 1]))
        if not has_forced:
            for k in range(i0, i1 + 1):
                labels[k] = "SUBGRADE"
        else:
            left, right = i0, i1
            cur_len = span_len
            turn_left = True
            while cur_len < min_length_m - 1e-6:
                expanded = False
                if turn_left and left > 0 and labels[left - 1] == "SUBGRADE":
                    left -= 1
                    labels[left] = kind
                    cur_len += float(ds_weights[left])
                    expanded = True
                elif (not turn_left) and right < n - 1 and labels[right + 1] == "SUBGRADE":
                    right += 1
                    labels[right] = kind
                    cur_len += float(ds_weights[right])
                    expanded = True
                elif left > 0 and labels[left - 1] == "SUBGRADE":
                    left -= 1
                    labels[left] = kind
                    cur_len += float(ds_weights[left])
                    expanded = True
                elif right < n - 1 and labels[right + 1] == "SUBGRADE":
                    right += 1
                    labels[right] = kind
                    cur_len += float(ds_weights[right])
                    expanded = True
                if not expanded:
                    break
                turn_left = not turn_left


def segment_and_cost_structures(
    sampled: SampledAlignment3D,
    profile: StandardProfile,
    regime: dict[str, Any],
    triggers: dict[str, Any],
) -> StructureSegmentation:
    """Segment alignment into SUBGRADE/BRIDGE/TUNNEL spans with hydrological & clearance controls."""
    s = sampled.s
    dz = np.nan_to_num(sampled.dz, nan=0.0)
    n = len(s)
    ds_weights = compute_station_weights(s)
    total_len = float(s[-1] - s[0]) if n > 1 else 0.0

    fill_h = np.maximum(0.0, dz)
    cut_d = np.maximum(0.0, -dz)

    br_thresh = float(triggers["bridge_fill_threshold_m"])
    tun_thresh = float(triggers["tunnel_cut_threshold_m"])
    min_br_len = float(triggers["min_bridge_length_m"])
    min_tun_len = float(triggers["min_tunnel_length_m"])
    river_clearance = float(triggers.get("river_flood_clearance_m", 6.0))
    girder_depth = float(triggers.get("bridge_girder_depth_m", 2.5))
    river_setback = float(triggers.get("river_abutment_setback_m", 30.0))

    water_code = sampled.water_code
    is_minor_stream = water_code == 1
    is_major_river = water_code == 2
    crossing_code = sampled.crossing_code
    # Only major rivers (code=2) and fill/level road/rail crossings force bridges; minor streams use culverts
    is_forced_cross = is_major_river | ((crossing_code > 0) & (dz > -5.0))

    labels: list[str] = ["SUBGRADE"] * n
    for i in range(n):
        cc = int(crossing_code[i])
        if cut_d[i] > tun_thresh:
            labels[i] = "TUNNEL"
        elif fill_h[i] > br_thresh or bool(is_major_river[i]) or (cc > 0 and dz[i] > -5.0):
            labels[i] = "BRIDGE"

    # Hydrological bank abutment/scour setback for major rivers (30 m each bank)
    _expand_river_abutment_setback(labels, s, is_major_river, river_setback)

    # Merge short subgrade gaps inside bridges (< 60 m) or tunnels (< 160 m, excluding daylight valleys)
    tun_gap_merge = float(triggers.get("tunnel_gap_merge_max_m", 160.0))
    _merge_short_subgrade_gaps(labels, ds_weights, "BRIDGE", min_br_len, dz=dz)
    _merge_short_subgrade_gaps(labels, ds_weights, "TUNNEL", tun_gap_merge, dz=dz)

    # Enforce minimum bridge (60 m) and tunnel (120 m) lengths
    _enforce_min_length(labels, ds_weights, np.zeros(n, dtype=bool), "TUNNEL", min_tun_len)
    _enforce_min_length(labels, ds_weights, is_forced_cross, "BRIDGE", min_br_len)

    # Clearance violation check on bridge stations including superstructure girder depth
    clearance_violation = 0.0
    req_river_dz = river_clearance + girder_depth
    req_road_dz = 5.0 + girder_depth
    req_rail_dz = 7.0 + girder_depth
    for i in range(n):
        if labels[i] == "BRIDGE":
            if bool(is_major_river[i]) and dz[i] < req_river_dz:
                clearance_violation += (req_river_dz - float(dz[i])) / req_river_dz
            cc = int(crossing_code[i])
            if cc == 1 and dz[i] < req_road_dz:
                clearance_violation += (req_road_dz - float(dz[i])) / req_road_dz
            elif cc == 2 and dz[i] < req_rail_dz:
                clearance_violation += (req_rail_dz - float(dz[i])) / req_rail_dz

    # G1 width scaling relative to baseline (JTG 23.0 m bridge, 10.25 m tunnel bore)
    g1 = profile.group("G1")
    br_w_scale = float(g1["bridge_deck_width_m"]) / 23.0
    tun_w_scale = float(g1["tunnel_single_bore_with_walkway_m"]) / 10.25

    br_base = float(regime["bridge_base_usd_per_m"])
    br_ref_h = float(regime["bridge_pier_height_ref_m"])
    br_pier_slope = float(regime["bridge_pier_slope_usd_per_m_per_m"])
    br_high_pier_h = float(triggers.get("bridge_high_pier_threshold_m", 60.0))
    br_high_pier_mult = float(triggers.get("bridge_high_pier_extra_slope_mult", 2.2))

    tun_base = float(regime["tunnel_twin_bore_base_usd_per_m"])
    tun_mults = regime["tunnel_length_multipliers"]
    tun_portal = float(regime["tunnel_portal_fixed_usd_each"])

    bridges: list[StructureSpan] = []
    bridge_cost = 0.0
    bridge_len = 0.0
    for i0, i1 in _contiguous_runs(labels, "BRIDGE"):
        span_len = float(np.sum(ds_weights[i0 : i1 + 1]))
        h_arr = np.maximum(5.0, dz[i0 : i1 + 1])
        h_pier = float(np.mean(h_arr))
        extra_pier = br_pier_slope * np.maximum(0.0, h_arr - br_ref_h) + br_high_pier_mult * br_pier_slope * np.maximum(
            0.0, h_arr - br_high_pier_h
        )
        u_arr = (br_base + extra_pier) * br_w_scale
        cost = float(np.sum(ds_weights[i0 : i1 + 1] * u_arr))
        bridge_cost += cost
        bridge_len += span_len
        bridges.append(
            StructureSpan(
                kind="BRIDGE",
                start_idx=i0,
                end_idx=i1,
                start_station_m=float(s[i0]),
                end_station_m=float(s[i1]),
                length_m=span_len,
                mean_height_or_depth_m=h_pier,
                cost_usd=cost,
                has_forced_crossing=bool(np.any(is_forced_cross[i0 : i1 + 1])),
            )
        )

    tunnels: list[StructureSpan] = []
    tunnel_cost = 0.0
    tunnel_len = 0.0
    m1 = float(tun_mults["le_1000m"])
    m2 = float(tun_mults["1000_to_3000m"])
    m3 = float(tun_mults["gt_3000m"])
    m4 = float(tun_mults.get("gt_4000m", m3 + 0.15))  # Extra ventilation shaft / adit tier beyond 4 km
    ovb_ref = float(triggers.get("tunnel_overburden_ref_m", 300.0))
    ovb_slope = float(triggers.get("tunnel_overburden_slope_per_m", 0.0002))
    for i0, i1 in _contiguous_runs(labels, "TUNNEL"):
        span_len = float(np.sum(ds_weights[i0 : i1 + 1]))
        d_cov = float(np.mean(np.maximum(0.0, -dz[i0 : i1 + 1])))
        l1 = min(span_len, 1000.0)
        l2 = max(0.0, min(span_len, 3000.0) - 1000.0)
        l3 = max(0.0, min(span_len, 4000.0) - 3000.0)
        l4 = max(0.0, span_len - 4000.0)
        d_cov_factor = 1.0 + ovb_slope * max(0.0, d_cov - ovb_ref)
        eff_len_cost = (l1 * m1 + l2 * m2 + l3 * m3 + l4 * m4) * tun_base * tun_w_scale * d_cov_factor
        cost = eff_len_cost + 2.0 * tun_portal
        tunnel_cost += cost
        tunnel_len += span_len
        tunnels.append(
            StructureSpan(
                kind="TUNNEL",
                start_idx=i0,
                end_idx=i1,
                start_station_m=float(s[i0]),
                end_station_m=float(s[i1]),
                length_m=span_len,
                mean_height_or_depth_m=d_cov,
                cost_usd=cost,
                has_forced_crossing=bool(np.any(crossing_code[i0 : i1 + 1] > 0)),
            )
        )

    sub_mask = np.asarray([lbl == "SUBGRADE" for lbl in labels], dtype=bool)
    tun_mask = np.asarray([lbl == "TUNNEL" for lbl in labels], dtype=bool)
    n_water = _count_mask_events(water_code > 0)
    n_rivers = _count_mask_events(is_major_river)
    n_culverts = _count_mask_events(is_minor_stream & sub_mask)
    n_road = _count_mask_events((crossing_code == 1) & (~tun_mask))
    n_rail = _count_mask_events((crossing_code == 2) & (~tun_mask))

    bridge_scale = br_base / 13500.0
    culvert_cost = float(regime.get("culvert_fixed_usd_each", 80_000.0 * bridge_scale))
    road_overpass_cost = float(regime.get("road_crossing_overpass_usd_each", 250_000.0 * bridge_scale))
    rail_overpass_cost = float(regime.get("rail_crossing_overpass_usd_each", 600_000.0 * bridge_scale))
    crossing_surcharge = (
        n_culverts * culvert_cost
        + n_road * road_overpass_cost
        + n_rail * rail_overpass_cost
    )

    subgrade_len = max(0.0, total_len - bridge_len - tunnel_len)
    btr = ((bridge_len + tunnel_len) / total_len * 100.0) if total_len > 0.0 else 0.0

    return StructureSegmentation(
        labels=labels,
        ds_weights_m=ds_weights,
        bridges=bridges,
        tunnels=tunnels,
        bridge_length_m=bridge_len,
        tunnel_length_m=tunnel_len,
        subgrade_length_m=subgrade_len,
        bridge_tunnel_ratio_pct=btr,
        bridge_cost_usd=bridge_cost,
        tunnel_cost_usd=tunnel_cost,
        crossing_surcharge_usd=crossing_surcharge,
        clearance_violation=clearance_violation,
        n_water_crossings=n_water,
        n_river_crossings=n_rivers,
        n_culverts=n_culverts,
        n_road_crossings=n_road,
        n_rail_crossings=n_rail,
    )
