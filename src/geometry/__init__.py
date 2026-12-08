"""3D highway alignment geometry engine (horizontal clothoids/arcs, vertical parabolas, 3D sampling)."""

from __future__ import annotations

from .alignment_3d import Alignment3D, SampledAlignment3D
from .horizontal import (
    HorizontalAlignment,
    HorizontalCurveGeometry,
    HorizontalCurveSpec,
    HorizontalSample,
    clothoid_local_coords,
)
from .vertical import VerticalAlignment, VerticalCurveGeometry, VerticalPVI, VerticalSample

__all__ = [
    "Alignment3D",
    "HorizontalAlignment",
    "HorizontalCurveGeometry",
    "HorizontalCurveSpec",
    "HorizontalSample",
    "SampledAlignment3D",
    "VerticalAlignment",
    "VerticalCurveGeometry",
    "VerticalPVI",
    "VerticalSample",
    "clothoid_local_coords",
]
