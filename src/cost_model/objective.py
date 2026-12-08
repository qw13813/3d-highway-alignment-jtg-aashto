"""Unified 3D alignment cost and standard-compliance evaluator (Golden Balance Tier)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.geometry.alignment_3d import Alignment3D, SampledAlignment3D
from src.standards.compliance_checker import ComplianceReport, check_alignment_compliance
from src.standards.spec_loader import StandardProfile
from src.terrain import CorridorTerrain, OSMConstraints

from .earthwork import EarthworkResult, compute_earthwork_and_haul
from .structures import StructureSegmentation, segment_and_cost_structures

DEFAULT_COST_CONFIG_PATH: Path = (
    Path(__file__).resolve().parents[2] / "data" / "cost_params" / "dual_cost_regimes.json"
)


def load_cost_config(path: Path | None = None) -> dict[str, Any]:
    """Load dual unit-cost regimes and structure triggers JSON."""
    target = Path(path) if path is not None else DEFAULT_COST_CONFIG_PATH
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass(frozen=True)
class CostBreakdown:
    """Itemized construction cost summary in normalized USD."""

    regime_name: str
    earthwork_cost_usd: float
    haul_cost_usd: float
    slope_protection_cost_usd: float
    bridge_cost_usd: float
    tunnel_cost_usd: float
    crossing_surcharge_usd: float
    pavement_cost_usd: float
    row_env_cost_usd: float
    total_cost_usd: float
    cost_per_km_usd: float
    total_length_m: float
    bridge_length_m: float
    tunnel_length_m: float
    bridge_tunnel_ratio_pct: float
    cut_volume_m3: float
    fill_volume_m3: float
    net_imbalance_m3: float


@dataclass(frozen=True)
class AlignmentEvaluation:
    """Complete evaluation output combining 3D samples, structures, earthwork, cost & compliance."""

    sampled_3d: SampledAlignment3D
    structures: StructureSegmentation
    earthwork: EarthworkResult
    cost: CostBreakdown
    compliance: ComplianceReport
    penalized_objective_usd: float


def evaluate_alignment_3d(
    alignment: Alignment3D,
    terrain: CorridorTerrain,
    osm: OSMConstraints | None,
    profile: StandardProfile,
    regime_name: str = "REGIME_CN_BASE",
    cost_cfg: dict[str, Any] | None = None,
    ds: float = 20.0,
    use_recoverable_foreslope: bool = False,
    soil_depth_scale: float = 1.0,
) -> AlignmentEvaluation:
    """Evaluate total Golden-Balance construction cost & full G1-G6 standard compliance."""
    cfg = cost_cfg if cost_cfg is not None else load_cost_config()
    regimes = cfg["regimes"]
    if regime_name not in regimes:
        raise KeyError(f"Unknown cost regime '{regime_name}'. Available: {list(regimes.keys())}")
    regime = regimes[regime_name]
    triggers = cfg["structure_triggers"]

    if not alignment.horizontal.is_geometrically_valid or not alignment.vertical.is_geometrically_valid:
        # Unrepaired baseline chromosomes with overlapping curves/tangents receive pure compliance penalty
        compliance = check_alignment_compliance(
            alignment.horizontal,
            alignment.vertical,
            profile,
            sampled_3d=None,
            structure_labels=None,
        )
        n_dummy = max(10, int(alignment.horizontal.total_length_m / ds))
        s_dummy = np.linspace(0.0, max(100.0, alignment.horizontal.total_length_m), n_dummy)
        z_dummy = np.zeros_like(s_dummy)
        dummy_sampled = SampledAlignment3D(
            s=s_dummy,
            x=z_dummy,
            y=z_dummy,
            heading_rad=z_dummy,
            curvature=z_dummy,
            h_elem=np.full(n_dummy, "TANGENT", dtype="U8"),
            z_design=z_dummy,
            grade_pct=z_dummy,
            v_elem=np.full(n_dummy, "TANGENT", dtype="U8"),
            z_ground=z_dummy,
            dz=z_dummy,
            terrain_cross_slope=z_dummy,
            water_code=np.zeros(n_dummy, dtype=np.uint8),
            is_built=np.zeros(n_dummy, dtype=bool),
            is_sensitive=np.zeros(n_dummy, dtype=bool),
            crossing_code=np.zeros(n_dummy, dtype=np.uint8),
        )
        from .earthwork import EarthworkResult
        from .structures import StructureSegmentation, compute_station_weights

        dummy_struct = StructureSegmentation(
            labels=["SUBGRADE"] * n_dummy,
            ds_weights_m=compute_station_weights(s_dummy),
            bridges=[],
            tunnels=[],
            bridge_length_m=0.0,
            tunnel_length_m=0.0,
            subgrade_length_m=float(s_dummy[-1]),
            bridge_tunnel_ratio_pct=0.0,
            bridge_cost_usd=0.0,
            tunnel_cost_usd=0.0,
            crossing_surcharge_usd=0.0,
            clearance_violation=0.0,
            n_water_crossings=0,
            n_river_crossings=0,
            n_culverts=0,
            n_road_crossings=0,
            n_rail_crossings=0,
        )
        dummy_ew = EarthworkResult(
            cut_volume_m3=0.0,
            fill_volume_m3=0.0,
            rock_cut_volume_m3=0.0,
            earth_cut_volume_m3=0.0,
            balanced_volume_m3=0.0,
            net_imbalance_m3=0.0,
            earthwork_cost_usd=0.0,
            haul_cost_usd=0.0,
            slope_protection_cost_usd=0.0,
            high_fill_length_m=0.0,
            high_cut_length_m=0.0,
            footprint_widths_m=np.zeros(n_dummy, dtype=np.float64),
        )
        # Base high cost + heavy geometric penalty proportional to violation
        base_invalid_cost = 1.0e9
        penalized = base_invalid_cost + 50_000_000.0 * compliance.total_violation
        dummy_cb = CostBreakdown(
            regime_name=regime_name,
            earthwork_cost_usd=0.0,
            haul_cost_usd=0.0,
            slope_protection_cost_usd=0.0,
            bridge_cost_usd=0.0,
            tunnel_cost_usd=0.0,
            crossing_surcharge_usd=0.0,
            pavement_cost_usd=0.0,
            row_env_cost_usd=0.0,
            total_cost_usd=base_invalid_cost,
            cost_per_km_usd=base_invalid_cost / max(1.0, float(s_dummy[-1]) / 1000.0),
            total_length_m=float(s_dummy[-1]),
            bridge_length_m=0.0,
            tunnel_length_m=0.0,
            bridge_tunnel_ratio_pct=0.0,
            cut_volume_m3=0.0,
            fill_volume_m3=0.0,
            net_imbalance_m3=0.0,
        )
        return AlignmentEvaluation(
            sampled_3d=dummy_sampled,
            structures=dummy_struct,
            earthwork=dummy_ew,
            cost=dummy_cb,
            compliance=compliance,
            penalized_objective_usd=penalized,
        )

    sampled = alignment.sample_on_terrain(terrain, osm=osm, ds=ds)
    nan_count = int(np.isnan(sampled.z_ground).sum())
    structures = segment_and_cost_structures(sampled, profile, regime, triggers)
    earthwork = compute_earthwork_and_haul(
        sampled,
        structures.labels,
        structures.ds_weights_m,
        profile,
        regime,
        triggers,
        use_recoverable_foreslope=use_recoverable_foreslope,
        soil_depth_scale=soil_depth_scale,
    )

    g1 = profile.group("G1")
    paved_width = (
        4.0 * float(g1["lane_width_m"])
        + 2.0 * float(g1["right_paved_shoulder_m"])
        + 2.0 * float(g1["left_paved_shoulder_m"])
    )
    total_len = float(sampled.s[-1] - sampled.s[0]) if len(sampled.s) > 1 else 0.0
    pavement_cost = paved_width * structures.subgrade_length_m * float(regime["pavement_usd_per_m2"])

    # ROW + environmental compensation cost
    row_rates = regime["row_usd_per_m2"]
    base_rate = float(row_rates["forest"])
    sens_rate = float(row_rates.get("protected_area", 22.0))
    built_rate = float(row_rates["urban_built"])
    water_rate = float(row_rates["water_river"])

    unit_row = np.full(len(sampled.s), base_rate, dtype=np.float64)
    unit_row[sampled.is_sensitive] = sens_rate
    unit_row[sampled.water_code > 0] = np.maximum(unit_row[sampled.water_code > 0], water_rate)
    unit_row[sampled.is_built] = built_rate

    eff_widths = earthwork.footprint_widths_m.copy()
    br_mask = np.asarray([lbl == "BRIDGE" for lbl in structures.labels], dtype=bool)
    eff_widths[br_mask & (~sampled.is_built)] *= 0.5  # bridges impact open ground only at piers; preserve urban demolition ROW
    row_env_cost = float(np.sum(eff_widths * structures.ds_weights_m * unit_row))

    total_cost = (
        earthwork.earthwork_cost_usd
        + earthwork.haul_cost_usd
        + earthwork.slope_protection_cost_usd
        + structures.bridge_cost_usd
        + structures.tunnel_cost_usd
        + structures.crossing_surcharge_usd
        + pavement_cost
        + row_env_cost
    )
    cost_per_km = (total_cost / (total_len / 1000.0)) if total_len > 0.0 else 0.0

    compliance = check_alignment_compliance(
        alignment.horizontal,
        alignment.vertical,
        profile,
        sampled_3d=sampled,
        structure_labels=structures.labels,
    )
    if nan_count > 0:
        v_by_grp = dict(compliance.violations_by_group)
        p_by_grp = dict(compliance.penalty_by_group)
        v_by_grp["BOUNDARY"] = [f"{nan_count} sampled stations fall outside DEM bounds (NaN elevation)"]
        p_by_grp["BOUNDARY"] = float(nan_count)
        compliance = ComplianceReport(
            profile_name=compliance.profile_name,
            is_feasible=False,
            total_violation=compliance.total_violation + float(nan_count),
            violations_by_group=v_by_grp,
            penalty_by_group=p_by_grp,
        )

    # Smooth penalty objective for Phase 3 optimizers (zero penalty when fully feasible & cleared)
    penalty_scale = 50_000_000.0
    penalized = total_cost + penalty_scale * (compliance.total_violation + structures.clearance_violation)

    cost_breakdown = CostBreakdown(
        regime_name=regime_name,
        earthwork_cost_usd=earthwork.earthwork_cost_usd,
        haul_cost_usd=earthwork.haul_cost_usd,
        slope_protection_cost_usd=earthwork.slope_protection_cost_usd,
        bridge_cost_usd=structures.bridge_cost_usd,
        tunnel_cost_usd=structures.tunnel_cost_usd,
        crossing_surcharge_usd=structures.crossing_surcharge_usd,
        pavement_cost_usd=pavement_cost,
        row_env_cost_usd=row_env_cost,
        total_cost_usd=total_cost,
        cost_per_km_usd=cost_per_km,
        total_length_m=total_len,
        bridge_length_m=structures.bridge_length_m,
        tunnel_length_m=structures.tunnel_length_m,
        bridge_tunnel_ratio_pct=structures.bridge_tunnel_ratio_pct,
        cut_volume_m3=earthwork.cut_volume_m3,
        fill_volume_m3=earthwork.fill_volume_m3,
        net_imbalance_m3=earthwork.net_imbalance_m3,
    )

    return AlignmentEvaluation(
        sampled_3d=sampled,
        structures=structures,
        earthwork=earthwork,
        cost=cost_breakdown,
        compliance=compliance,
        penalized_objective_usd=penalized,
    )
