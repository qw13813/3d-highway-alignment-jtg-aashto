"""Two-stage 3D highway alignment optimizer and metaheuristic baselines."""

from __future__ import annotations

from .baselines import StandardDE, StandardGA, StandardPSO
from .encoding import CorridorCodec
from .stage1_corridor import CorridorSeed, generate_corridor_seeds
from .stage2_joint_3d import (
    OptimizationResult,
    TwoStageHybridOptimizer,
    is_better,
    is_fully_feasible,
    total_violation,
)

__all__ = [
    "CorridorCodec",
    "CorridorSeed",
    "OptimizationResult",
    "StandardDE",
    "StandardGA",
    "StandardPSO",
    "TwoStageHybridOptimizer",
    "generate_corridor_seeds",
    "is_better",
    "is_fully_feasible",
    "total_violation",
]
