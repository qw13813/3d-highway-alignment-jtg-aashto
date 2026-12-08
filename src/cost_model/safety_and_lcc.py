"""Post-hoc RQ4 3D operating-speed safety (V85 car+truck / Lamm criteria) and bidirectional 30-year LCC module."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.geometry.alignment_3d import Alignment3D, SampledAlignment3D

from .objective import CostBreakdown, load_cost_config
from .structures import StructureSegmentation


@dataclass(frozen=True)
class SafetyMetrics:
    """Lamm (1999) operating-speed consistency, truck crawl differential & horizontal/vertical risk summary."""

    design_speed_kmh: float
    min_v85_kmh: float
    mean_v85_kmh: float
    max_v85_kmh: float
    lamm_crit1_max_diff_kmh: float
    lamm_crit2_max_delta_v85_kmh: float
    lamm_crit1_tier: str
    lamm_crit2_tier: str
    overall_lamm_tier: str
    ccr_gon_per_km: float
    min_radius_used_m: float
    max_grade_used_pct: float
    pct_steep_grade_gt3: float
    min_truck_v85_kmh: float = 0.0
    max_car_truck_speed_diff_kmh: float = 0.0
    max_truck_speed_drop_kmh: float = 0.0
    truck_diff_tier: str = "GOOD"
    overall_safety_tier: str = "GOOD"


@dataclass(frozen=True)
class LCCBreakdown:
    """30-year discounted Agency LCC (CAPEX + O&M) and bidirectional Road-User PV."""

    regime_name: str
    analysis_years: int
    discount_rate: float
    aadt: float
    capex_usd: float
    om_30yr_pv_usd: float
    user_cost_30yr_pv_usd: float
    agency_lcc_30yr_usd: float
    total_social_lcc_30yr_usd: float


def _lamm_tier(val: float) -> str:
    if val <= 10.0 + 1e-6:
        return "GOOD"
    if val <= 20.0 + 1e-6:
        return "FAIR"
    return "POOR"


def _truck_diff_tier(val: float) -> str:
    """AASHTO (2018) / JTG heavy-truck upgrade speed-reduction criterion (<=15 GOOD, <=25 FAIR, >25 POOR)."""
    if val <= 15.0 + 1e-6:
        return "GOOD"
    if val <= 25.0 + 1e-6:
        return "FAIR"
    return "POOR"


def _worst_tier(*tiers: str) -> str:
    rank = {"GOOD": 0, "FAIR": 1, "POOR": 2}
    return max(tiers, key=lambda t: rank.get(t, 0))


def _simulate_truck_speed_profile(
    s_arr: np.ndarray,
    grade_pct: np.ndarray,
    v_car: np.ndarray,
    forward: bool = True,
) -> np.ndarray:
    """Simulate kinematic heavy-truck crawl/downgrade profile (AASHTO Fig. 3-20 / JTG B05-2015 style).

    Returns array aligned with forward station indices of `s_arr`.
    """
    n = len(s_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    if forward:
        s_dir = s_arr
        g_dir = grade_pct
        vc_dir = v_car
    else:
        s_dir = s_arr[::-1]
        g_dir = -grade_pct[::-1]
        vc_dir = v_car[::-1]

    v_trk = np.empty(n, dtype=np.float64)
    v = min(75.0, float(vc_dir[0]) - 6.0)
    v_trk[0] = v
    for i in range(1, n):
        ds = abs(float(s_dir[i] - s_dir[i - 1]))
        g = float(g_dir[i])
        if g > 0.0:
            v_eq = max(30.0, 75.0 - 8.5 * max(0.0, g - 1.5))
            l_rel = 450.0
        else:
            v_eq = max(45.0, 75.0 - 5.5 * max(0.0, abs(g) - 3.0))
            l_rel = 600.0
        if ds > 0.0:
            v = v_eq + (v - v_eq) * math.exp(-ds / l_rel)
        v = min(v, float(vc_dir[i]) - 5.0)
        v_trk[i] = v

    return v_trk if forward else v_trk[::-1]


def _station_car_v85(sampled: SampledAlignment3D, design_speed_kmh: float = 80.0) -> np.ndarray:
    """Compute 3D station-by-station passenger-car V85 from instantaneous curvature and longitudinal grade."""
    v_top = design_speed_kmh + 8.0
    abs_k = np.abs(sampled.curvature)
    abs_g = np.abs(sampled.grade_pct)
    inv_r_pen = np.zeros(len(sampled.s), dtype=np.float64)
    curved = abs_k > 1e-6
    if np.any(curved):
        r_inst = 1.0 / np.maximum(abs_k[curved], 1e-6)
        inv_r_pen[curved] = 3900.0 / np.maximum(r_inst, 100.0)
    grade_pen = 1.8 * np.maximum(0.0, abs_g - 3.0)
    return np.clip(v_top - inv_r_pen - grade_pen, 50.0, v_top)


def evaluate_operating_speed_safety(
    alignment: Alignment3D,
    sampled: SampledAlignment3D,
    design_speed_kmh: float = 80.0,
) -> SafetyMetrics:
    """Compute 3D curvature+grade V85 speeds, Lamm Criteria I/II, truck crawl diff, and CCR (gon/km)."""
    v_top = design_speed_kmh + 8.0
    total_len_km = max(1e-6, float(sampled.s[-1] - sampled.s[0]) / 1000.0) if len(sampled.s) > 1 else 1e-6
    abs_g = np.abs(sampled.grade_pct)

    elem_speeds: list[float] = []
    curve_speeds: list[float] = []
    # Evaluate ordered horizontal elements using tangent-length-dependent V85 and 3D curve V85(R, |g|)
    for tan in alignment.horizontal.tangents:
        if tan.length_m > 1.0:
            v_tan = design_speed_kmh + 8.0 * (1.0 - math.exp(-max(tan.length_m, 0.0) / 400.0))
            elem_speeds.append(v_tan)
        if tan.index < len(alignment.horizontal.curves):
            cv = alignment.horizontal.curves[tan.index]
            in_cv = (sampled.s >= cv.ts_station_m - 1e-6) & (sampled.s <= cv.st_station_m + 1e-6)
            if np.any(in_cv):
                g_cv = float(np.mean(abs_g[in_cv]))
            elif len(sampled.s) > 0:
                mid_cv = 0.5 * (cv.ts_station_m + cv.st_station_m)
                g_cv = float(abs_g[int(np.argmin(np.abs(sampled.s - mid_cv)))])
            else:
                g_cv = 0.0
            v_c = max(50.0, min(v_top, v_top - 3900.0 / max(cv.radius_m, 100.0) - 1.8 * max(0.0, g_cv - 3.0)))
            elem_speeds.append(v_c)
            curve_speeds.append(v_c)

    if not elem_speeds:
        v_tan_full = design_speed_kmh + 8.0 * (1.0 - math.exp(-total_len_km * 1000.0 / 400.0))
        elem_speeds = [v_tan_full]

    v_car = _station_car_v85(sampled, design_speed_kmh=design_speed_kmh)
    v_trk_fwd = _simulate_truck_speed_profile(sampled.s, sampled.grade_pct, v_car, forward=True)
    v_trk_rev = _simulate_truck_speed_profile(sampled.s, sampled.grade_pct, v_car, forward=False)

    min_truck_v85 = float(min(np.min(v_trk_fwd), np.min(v_trk_rev))) if len(v_car) > 0 else 0.0
    max_car_truck_diff = (
        float(max(np.max(v_car - v_trk_fwd), np.max(v_car - v_trk_rev))) if len(v_car) > 0 else 0.0
    )
    max_truck_speed_drop = max(0.0, 75.0 - min_truck_v85) if len(v_car) > 0 else 0.0

    crit1_targets = curve_speeds if curve_speeds else elem_speeds
    crit1 = max(abs(v - design_speed_kmh) for v in crit1_targets)
    crit2 = max((abs(elem_speeds[i] - elem_speeds[i - 1]) for i in range(1, len(elem_speeds))), default=0.0)
    t1 = _lamm_tier(crit1)
    t2 = _lamm_tier(crit2)
    t_trk = _truck_diff_tier(max_truck_speed_drop)
    overall_lamm = _worst_tier(t1, t2)
    overall_safety = _worst_tier(overall_lamm, t_trk)

    total_deflection_rad = sum(cv.delta_rad for cv in alignment.horizontal.curves)
    ccr_gon_per_km = (total_deflection_rad * (200.0 / math.pi)) / total_len_km

    min_r = min((cv.radius_m for cv in alignment.horizontal.curves), default=float("inf"))
    max_g = float(np.max(abs_g)) if len(abs_g) > 0 else 0.0
    pct_gt3 = float(np.mean(abs_g > 3.0) * 100.0) if len(abs_g) > 0 else 0.0

    return SafetyMetrics(
        design_speed_kmh=float(design_speed_kmh),
        min_v85_kmh=float(np.min(v_car)),
        mean_v85_kmh=float(np.mean(v_car)),
        max_v85_kmh=float(np.max(v_car)),
        lamm_crit1_max_diff_kmh=float(crit1),
        lamm_crit2_max_delta_v85_kmh=float(crit2),
        lamm_crit1_tier=t1,
        lamm_crit2_tier=t2,
        overall_lamm_tier=overall_lamm,
        ccr_gon_per_km=float(ccr_gon_per_km),
        min_radius_used_m=float(min_r),
        max_grade_used_pct=float(max_g),
        pct_steep_grade_gt3=pct_gt3,
        min_truck_v85_kmh=min_truck_v85,
        max_car_truck_speed_diff_kmh=max_car_truck_diff,
        max_truck_speed_drop_kmh=max_truck_speed_drop,
        truck_diff_tier=t_trk,
        overall_safety_tier=overall_safety,
    )


def evaluate_30yr_lcc(
    cost_breakdown: CostBreakdown,
    structures: StructureSegmentation,
    sampled: SampledAlignment3D,
    safety: SafetyMetrics | None = None,
    regime_name: str = "REGIME_CN_BASE",
    aadt: float | None = None,
    truck_share: float | None = None,
    analysis_years: int | None = None,
    discount_rate: float | None = None,
    cost_cfg: dict[str, Any] | None = None,
    user_cost_scale: float = 1.0,
) -> LCCBreakdown:
    """Compute station-integrated bidirectional 30-year Agency LCC and Social LCC from JSON config."""
    cfg = cost_cfg if cost_cfg is not None else load_cost_config()
    lcc_cfg = cfg["lcc_params"]
    om_base = lcc_cfg["om_usd_per_km_yr_base"]
    usr_base = lcc_cfg["user_cost_base"]

    eff_aadt = float(lcc_cfg["aadt_default"] if aadt is None else aadt)
    eff_truck_share = float(lcc_cfg["truck_share"] if truck_share is None else truck_share)
    eff_years = int(lcc_cfg["analysis_years"] if analysis_years is None else analysis_years)
    eff_disc = float(lcc_cfg["discount_rate"] if discount_rate is None else discount_rate)

    pv_factor = (
        (1.0 - (1.0 + eff_disc) ** (-eff_years)) / eff_disc
        if eff_disc > 0.0
        else float(eff_years)
    )

    # Scale O&M strictly by the structural regime's bridge/tunnel CAPEX ratios
    regimes = cfg["regimes"]
    if regime_name in regimes:
        reg = regimes[regime_name]
        br_scale = float(reg["bridge_base_usd_per_m"]) / 13500.0
        tun_scale = float(reg["tunnel_twin_bore_base_usd_per_m"]) / 19500.0
    else:
        br_scale = 1.0
        tun_scale = 1.0

    sub_km = structures.subgrade_length_m / 1000.0
    br_km = structures.bridge_length_m / 1000.0
    tun_km = structures.tunnel_length_m / 1000.0

    annual_om = (
        sub_km * float(om_base["subgrade"])
        + br_km * float(om_base["bridge"]) * br_scale
        + tun_km * float(om_base["tunnel"]) * tun_scale
    )
    om_pv = annual_om * pv_factor

    # Station-by-station bidirectional integration eliminates Jensen bias & preserves VOT/VOC regime invariance
    design_spd = safety.design_speed_kmh if safety is not None else 80.0
    ds_km = structures.ds_weights_m / 1000.0
    abs_g = np.abs(sampled.grade_pct) if len(sampled.grade_pct) > 0 else np.zeros_like(ds_km)
    v_car = _station_car_v85(sampled, design_speed_kmh=design_spd)
    v_trk_fwd = _simulate_truck_speed_profile(sampled.s, sampled.grade_pct, v_car, forward=True)
    v_trk_rev = _simulate_truck_speed_profile(sampled.s, sampled.grade_pct, v_car, forward=False)

    vot_car = float(usr_base["vot_car_usd_per_hr"]) * user_cost_scale
    vot_trk = float(usr_base["vot_truck_usd_per_hr"]) * user_cost_scale
    voc_car_base = float(usr_base["voc_car_usd_per_km"]) * user_cost_scale
    voc_trk_base = float(usr_base["voc_truck_usd_per_km"]) * user_cost_scale
    g_car_slope = float(usr_base["grade_voc_car_slope"])
    g_trk_slope = float(usr_base["grade_voc_truck_slope"])

    voc_car_arr = voc_car_base * (1.0 + g_car_slope * abs_g)
    voc_trk_arr = voc_trk_base * (1.0 + g_trk_slope * abs_g)

    car_time_hr = float(np.sum(ds_km / np.maximum(v_car, 1.0)))
    trk_time_hr = 0.5 * (
        float(np.sum(ds_km / np.maximum(v_trk_fwd, 1.0)))
        + float(np.sum(ds_km / np.maximum(v_trk_rev, 1.0)))
    )
    car_voc_trip = float(np.sum(ds_km * voc_car_arr))
    trk_voc_trip = float(np.sum(ds_km * voc_trk_arr))

    daily_cars = eff_aadt * (1.0 - eff_truck_share)
    daily_trks = eff_aadt * eff_truck_share
    annual_user = 365.0 * (
        daily_cars * (car_voc_trip + car_time_hr * vot_car)
        + daily_trks * (trk_voc_trip + trk_time_hr * vot_trk)
    )
    user_pv = annual_user * pv_factor

    capex = float(cost_breakdown.total_cost_usd)
    agency_lcc = capex + om_pv
    total_social_lcc = agency_lcc + user_pv

    return LCCBreakdown(
        regime_name=regime_name,
        analysis_years=eff_years,
        discount_rate=eff_disc,
        aadt=eff_aadt,
        capex_usd=capex,
        om_30yr_pv_usd=om_pv,
        user_cost_30yr_pv_usd=user_pv,
        agency_lcc_30yr_usd=agency_lcc,
        total_social_lcc_30yr_usd=total_social_lcc,
    )
