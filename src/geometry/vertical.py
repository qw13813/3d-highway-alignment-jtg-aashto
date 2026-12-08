"""Vertical alignment builder with exact parabolic vertical curves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class VerticalPVI:
    """Interior Point of Vertical Intersection."""

    station_m: float
    elev_m: float
    k_value_m_per_pct: float  # R_v = 100 * K


@dataclass(frozen=True)
class VerticalCurveGeometry:
    """Resolved parabolic vertical curve (BVC -> PVI -> EVC)."""

    index: int
    pvi_station_m: float
    pvi_elev_m: float
    g_in_pct: float
    g_out_pct: float
    grade_change_pct: float  # A = |g_out - g_in| in %
    k_value_m_per_pct: float
    radius_v_m: float
    length_m: float
    bvc_station_m: float
    bvc_elev_m: float
    evc_station_m: float
    evc_elev_m: float
    curve_type: str  # "CREST" or "SAG"


@dataclass(frozen=True)
class VerticalGradeSegment:
    """Tangent grade segment between consecutive PVIs (inclusive of endpoint grades)."""

    index: int
    start_station_m: float
    end_station_m: float
    length_m: float
    grade_pct: float
    delta_h_m: float


@dataclass(frozen=True)
class VerticalSample:
    """Evaluated elevations, instantaneous grades, and element labels at stations."""

    stations: np.ndarray
    z_design: np.ndarray
    grade_pct: np.ndarray
    element_type: np.ndarray


class VerticalAlignment:
    """Continuous parabolic vertical profile along horizontal chainage `s in [0, total_length_m]`."""

    def __init__(
        self,
        start_elev_m: float,
        end_elev_m: float,
        total_length_m: float,
        pvis: Sequence[VerticalPVI] = (),
    ) -> None:
        self.start_elev_m = float(start_elev_m)
        self.end_elev_m = float(end_elev_m)
        self.total_length_m = float(total_length_m)
        self.pvis = list(pvis)

        self.grade_segments: list[VerticalGradeSegment] = []
        self.curves: list[VerticalCurveGeometry] = []
        self.geometry_errors: list[str] = []

        self._build()

    @property
    def is_geometrically_valid(self) -> bool:
        return len(self.geometry_errors) == 0

    def _build(self) -> None:
        if self.total_length_m <= 0.0:
            self.geometry_errors.append("total_length_m must be positive.")
            return

        nodes: list[tuple[float, float]] = [(0.0, self.start_elev_m)]
        for p in self.pvis:
            nodes.append((float(p.station_m), float(p.elev_m)))
        nodes.append((self.total_length_m, self.end_elev_m))

        for i in range(len(nodes) - 1):
            s0, z0 = nodes[i]
            s1, z1 = nodes[i + 1]
            dx = s1 - s0
            if dx <= 1e-6:
                self.geometry_errors.append(
                    f"PVI stations not strictly increasing between node {i} ({s0:.2f}) and {i+1} ({s1:.2f})."
                )
                return
            grade_pct = (z1 - z0) / dx * 100.0
            self.grade_segments.append(
                VerticalGradeSegment(
                    index=i,
                    start_station_m=s0,
                    end_station_m=s1,
                    length_m=dx,
                    grade_pct=grade_pct,
                    delta_h_m=z1 - z0,
                )
            )

        for m, pvi in enumerate(self.pvis):
            g_in = self.grade_segments[m].grade_pct
            g_out = self.grade_segments[m + 1].grade_pct
            A = abs(g_out - g_in)
            k_val = float(pvi.k_value_m_per_pct)
            if k_val <= 0.0:
                self.geometry_errors.append(f"PVI {m}: k_value_m_per_pct must be positive.")
                continue
            Lv = k_val * A
            half_L = 0.5 * Lv
            bvc_s = pvi.station_m - half_L
            evc_s = pvi.station_m + half_L
            bvc_z = pvi.elev_m - (g_in / 100.0) * half_L
            evc_z = pvi.elev_m + (g_out / 100.0) * half_L
            ctype = "CREST" if g_out < g_in else "SAG"

            if bvc_s < -1e-6 or evc_s > self.total_length_m + 1e-6:
                self.geometry_errors.append(
                    f"Vertical curve {m} extends outside [0, {self.total_length_m:.2f}]: "
                    f"[{bvc_s:.2f}, {evc_s:.2f}]."
                )

            self.curves.append(
                VerticalCurveGeometry(
                    index=m,
                    pvi_station_m=pvi.station_m,
                    pvi_elev_m=pvi.elev_m,
                    g_in_pct=g_in,
                    g_out_pct=g_out,
                    grade_change_pct=A,
                    k_value_m_per_pct=k_val,
                    radius_v_m=100.0 * k_val,
                    length_m=Lv,
                    bvc_station_m=bvc_s,
                    bvc_elev_m=bvc_z,
                    evc_station_m=evc_s,
                    evc_elev_m=evc_z,
                    curve_type=ctype,
                )
            )

        for m in range(len(self.curves) - 1):
            if self.curves[m].evc_station_m > self.curves[m + 1].bvc_station_m + 1e-6:
                self.geometry_errors.append(
                    f"Vertical curve overlap between PVI {m} (EVC={self.curves[m].evc_station_m:.2f}) "
                    f"and PVI {m+1} (BVC={self.curves[m+1].bvc_station_m:.2f})."
                )

    def sample(self, stations: np.ndarray) -> VerticalSample:
        """Evaluate exact parabolic elevation and grade at `stations`."""
        if not self.is_geometrically_valid:
            raise ValueError(f"Cannot evaluate invalid VerticalAlignment: {self.geometry_errors}")

        s_raw = np.asarray(stations, dtype=np.float64)
        if np.any(s_raw < -1e-2) or np.any(s_raw > self.total_length_m + 1e-2):
            raise ValueError(
                f"Requested stations out of range [0, {self.total_length_m:.2f}]: "
                f"[{float(np.min(s_raw)):.2f}, {float(np.max(s_raw)):.2f}]."
            )
        s_arr = np.clip(s_raw, 0.0, self.total_length_m)
        z_out = np.full_like(s_arr, np.nan)
        g_out = np.full_like(s_arr, np.nan)
        elem_out = np.full(s_arr.shape, "TANGENT", dtype="U8")

        # Baseline piecewise-linear grade profile
        for seg in self.grade_segments:
            mask = (s_arr >= seg.start_station_m - 1e-9) & (s_arr <= seg.end_station_m + 1e-9)
            if not np.any(mask):
                continue
            z_start = (
                self.start_elev_m
                if seg.index == 0
                else self.pvis[seg.index - 1].elev_m
            )
            g_dec = seg.grade_pct / 100.0
            z_out[mask] = z_start + g_dec * (s_arr[mask] - seg.start_station_m)
            g_out[mask] = seg.grade_pct

        # Override within parabolic vertical curves
        for cv in self.curves:
            if cv.length_m <= 1e-9:
                continue
            mask = (s_arr >= cv.bvc_station_m - 1e-9) & (s_arr <= cv.evc_station_m + 1e-9)
            if not np.any(mask):
                continue
            dx = np.clip(s_arr[mask] - cv.bvc_station_m, 0.0, cv.length_m)
            g1 = cv.g_in_pct / 100.0
            g2 = cv.g_out_pct / 100.0
            rate = (g2 - g1) / cv.length_m
            z_out[mask] = cv.bvc_elev_m + g1 * dx + 0.5 * rate * (dx**2)
            g_out[mask] = (g1 + rate * dx) * 100.0
            elem_out[mask] = cv.curve_type

        return VerticalSample(
            stations=s_arr,
            z_design=z_out,
            grade_pct=g_out,
            element_type=elem_out,
        )
