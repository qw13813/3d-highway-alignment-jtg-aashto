"""Unified 3D highway alignment wrapper coupling geometry with DEM terrain & OSM controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.terrain import CorridorTerrain, OSMConstraints

from .horizontal import HorizontalAlignment
from .vertical import VerticalAlignment


@dataclass(frozen=True)
class SampledAlignment3D:
    """Dense 3D alignment station table enriched with DEM and OSM attributes."""

    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading_rad: np.ndarray
    curvature: np.ndarray
    h_elem: np.ndarray
    z_design: np.ndarray
    grade_pct: np.ndarray
    v_elem: np.ndarray
    z_ground: np.ndarray
    dz: np.ndarray  # positive = fill, negative = cut
    terrain_cross_slope: np.ndarray
    water_code: np.ndarray  # 0 = none, 1 = minor stream (culvert), 2 = major river/water (bridge)
    is_built: np.ndarray
    is_sensitive: np.ndarray
    crossing_code: np.ndarray

    @property
    def is_water(self) -> np.ndarray:
        return self.water_code > 0

    @property
    def is_minor_stream(self) -> np.ndarray:
        return self.water_code == 1

    @property
    def is_major_river(self) -> np.ndarray:
        return self.water_code == 2


class Alignment3D:
    """Coupled horizontal and vertical highway alignment."""

    def __init__(
        self,
        horizontal: HorizontalAlignment,
        vertical: VerticalAlignment,
    ) -> None:
        self.horizontal = horizontal
        self.vertical = vertical
        if abs(horizontal.total_length_m - vertical.total_length_m) > 1e-2:
            raise ValueError(
                f"Horizontal length ({horizontal.total_length_m:.2f} m) != "
                f"Vertical length ({vertical.total_length_m:.2f} m)."
            )

    def sample_on_terrain(
        self,
        terrain: CorridorTerrain,
        osm: OSMConstraints | None = None,
        ds: float = 20.0,
    ) -> SampledAlignment3D:
        """Discretize alignment at `ds` meters and sample DEM ground elevation, cross-slope & OSM."""
        h_samp = self.horizontal.sample(ds=ds)
        v_samp = self.vertical.sample(np.clip(h_samp.s, 0.0, self.vertical.total_length_m))

        z_ground = np.asarray(terrain.sample_elevation(h_samp.x, h_samp.y), dtype=np.float64)
        dz = v_samp.z_design - z_ground

        gx, gy = terrain.sample_gradient(h_samp.x, h_samp.y)
        cross_slope = np.abs(-np.sin(h_samp.heading_rad) * gx + np.cos(h_samp.heading_rad) * gy)

        if osm is not None:
            water_code, is_built, is_sensitive, crossing_code = osm.sample_masks(h_samp.x, h_samp.y)
        else:
            n = len(h_samp.s)
            water_code = np.zeros(n, dtype=np.uint8)
            is_built = np.zeros(n, dtype=bool)
            is_sensitive = np.zeros(n, dtype=bool)
            crossing_code = np.zeros(n, dtype=np.uint8)

        return SampledAlignment3D(
            s=h_samp.s,
            x=h_samp.x,
            y=h_samp.y,
            heading_rad=h_samp.heading_rad,
            curvature=h_samp.curvature,
            h_elem=h_samp.element_type,
            z_design=v_samp.z_design,
            grade_pct=v_samp.grade_pct,
            v_elem=v_samp.element_type,
            z_ground=z_ground,
            dz=dz,
            terrain_cross_slope=cross_slope,
            water_code=np.asarray(water_code, dtype=np.uint8),
            is_built=is_built,
            is_sensitive=is_sensitive,
            crossing_code=crossing_code,
        )
