"""Golden-Balance 3D highway cost engine (earthwork, mass-haul, structures, dual regimes)."""

from __future__ import annotations

from .earthwork import EarthworkResult, compute_earthwork_and_haul
from .objective import (
    DEFAULT_COST_CONFIG_PATH,
    AlignmentEvaluation,
    CostBreakdown,
    evaluate_alignment_3d,
    load_cost_config,
)
from .safety_and_lcc import (
    LCCBreakdown,
    SafetyMetrics,
    evaluate_30yr_lcc,
    evaluate_operating_speed_safety,
)
from .structures import (
    StructureSegmentation,
    StructureSpan,
    compute_station_weights,
    segment_and_cost_structures,
)

__all__ = [
    "AlignmentEvaluation",
    "CostBreakdown",
    "DEFAULT_COST_CONFIG_PATH",
    "EarthworkResult",
    "LCCBreakdown",
    "SafetyMetrics",
    "StructureSegmentation",
    "StructureSpan",
    "compute_earthwork_and_haul",
    "compute_station_weights",
    "evaluate_30yr_lcc",
    "evaluate_alignment_3d",
    "evaluate_operating_speed_safety",
    "load_cost_config",
    "segment_and_cost_structures",
]
