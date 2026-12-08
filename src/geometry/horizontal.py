"""Horizontal alignment builder with exact Euler clothoid spirals (via scipy.special.fresnel)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.special import fresnel


def clothoid_local_coords(
    arc_s: np.ndarray | float,
    radius_m: float,
    spiral_len_m: float,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Compute exact local clothoid coordinates `(x, y, deflection_rad)` from TS along tangent.

    Uses standard normalized Fresnel integrals `S(u), C(u)` where `u = l / sqrt(pi * R * Ls)`.
    Handles `spiral_len_m == 0` cleanly.
    """
    scalar = np.ndim(arc_s) == 0
    s_arr = np.atleast_1d(np.asarray(arc_s, dtype=np.float64))
    if spiral_len_m <= 0.0:
        zeros = np.zeros_like(s_arr)
        if scalar:
            return 0.0, 0.0, 0.0
        return zeros, zeros, zeros

    scale = math.sqrt(math.pi * radius_m * spiral_len_m)
    u = s_arr / scale
    s_val, c_val = fresnel(u)
    x_loc = scale * c_val
    y_loc = scale * s_val
    beta = (s_arr**2) / (2.0 * radius_m * spiral_len_m)
    if scalar:
        return float(x_loc[0]), float(y_loc[0]), float(beta[0])
    return x_loc, y_loc, beta


@dataclass(frozen=True)
class HorizontalCurveSpec:
    """Input specification for an interior horizontal PI curve."""

    pi_xy: tuple[float, float]
    radius_m: float
    spiral_len_m: float = 0.0


@dataclass(frozen=True)
class HorizontalCurveGeometry:
    """Resolved geometric parameters for a single horizontal curve (TS -> SC -> CS -> ST)."""

    index: int
    pi_xy: tuple[float, float]
    radius_m: float
    spiral_len_m: float
    turn_sign: int  # +1 = left (CCW), -1 = right (CW), 0 = collinear
    delta_rad: float
    delta_deg: float
    beta_s_rad: float
    delta_c_rad: float
    shift_p_m: float
    tangent_offset_q_m: float
    tangent_dist_T_m: float
    circular_len_m: float
    total_curve_len_m: float
    ts_station_m: float
    sc_station_m: float
    cs_station_m: float
    st_station_m: float
    ts_xy: tuple[float, float]
    st_xy: tuple[float, float]
    in_heading_rad: float
    out_heading_rad: float
    circular_center_xy: tuple[float, float]
    sc_angle_from_center_rad: float


@dataclass(frozen=True)
class HorizontalTangentInfo:
    """Resolved straight tangent segment between consecutive elements."""

    index: int
    start_station_m: float
    end_station_m: float
    length_m: float
    is_between_curves: bool
    adjacent_same_direction: bool | None


@dataclass(frozen=True)
class HorizontalSample:
    """Dense sampled horizontal alignment arrays."""

    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading_rad: np.ndarray
    curvature: np.ndarray
    element_type: np.ndarray


def _wrap_angle_rad(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class HorizontalAlignment:
    """Continuous 2D highway horizontal alignment composed of tangents, clothoids, and circular arcs."""

    def __init__(
        self,
        origin_xy: tuple[float, float],
        dest_xy: tuple[float, float],
        curves: Sequence[HorizontalCurveSpec] = (),
    ) -> None:
        self.origin_xy = (float(origin_xy[0]), float(origin_xy[1]))
        self.dest_xy = (float(dest_xy[0]), float(dest_xy[1]))
        self.curve_specs = list(curves)

        self.curves: list[HorizontalCurveGeometry] = []
        self.tangents: list[HorizontalTangentInfo] = []
        self.geometry_errors: list[str] = []
        self.total_length_m: float = 0.0

        self._build()

    @property
    def is_geometrically_valid(self) -> bool:
        return len(self.geometry_errors) == 0

    def _build(self) -> None:
        pts = [self.origin_xy] + [tuple(map(float, c.pi_xy)) for c in self.curve_specs] + [self.dest_xy]
        n_legs = len(pts) - 1
        leg_lengths: list[float] = []
        leg_headings: list[float] = []

        for i in range(n_legs):
            dx = pts[i + 1][0] - pts[i][0]
            dy = pts[i + 1][1] - pts[i][1]
            dist = math.hypot(dx, dy)
            if dist <= 1e-6:
                self.geometry_errors.append(f"Degenerate zero-length PI leg {i}.")
            leg_lengths.append(dist)
            leg_headings.append(math.atan2(dy, dx))

        if not self.curve_specs:
            self.total_length_m = leg_lengths[0]
            self.tangents.append(
                HorizontalTangentInfo(
                    index=0,
                    start_station_m=0.0,
                    end_station_m=self.total_length_m,
                    length_m=self.total_length_m,
                    is_between_curves=False,
                    adjacent_same_direction=None,
                )
            )
            return

        # Compute curve tangent distances T_k first to check overlaps along each PI leg
        raw_curve_params: list[dict[str, float | int | tuple[float, float]]] = []
        for idx, spec in enumerate(self.curve_specs):
            R = float(spec.radius_m)
            Ls = float(spec.spiral_len_m)
            if R <= 0.0 or Ls < 0.0:
                self.geometry_errors.append(f"Curve {idx}: invalid R={R} or Ls={Ls}.")
                continue

            h_in = leg_headings[idx]
            h_out = leg_headings[idx + 1]
            signed_delta = _wrap_angle_rad(h_out - h_in)
            delta = abs(signed_delta)
            turn_sign = 1 if signed_delta > 1e-9 else (-1 if signed_delta < -1e-9 else 0)

            if delta < 1e-6:
                self.geometry_errors.append(f"Curve {idx}: near-zero deflection angle.")
                continue

            beta_s = Ls / (2.0 * R) if Ls > 0.0 else 0.0
            delta_c = delta - 2.0 * beta_s
            if delta_c < -1e-9:
                self.geometry_errors.append(
                    f"Curve {idx}: spiral overlap (2*beta_s={math.degrees(2*beta_s):.2f} deg > delta={math.degrees(delta):.2f} deg)."
                )
            delta_c = max(0.0, delta_c)

            xs_loc, ys_loc, _ = clothoid_local_coords(Ls, R, Ls)
            p_shift = ys_loc - R * (1.0 - math.cos(beta_s))
            q_off = xs_loc - R * math.sin(beta_s)
            T = (R + p_shift) * math.tan(delta / 2.0) + q_off
            Lc = R * delta_c
            L_curve = Lc + 2.0 * Ls

            raw_curve_params.append(
                {
                    "idx": idx,
                    "R": R,
                    "Ls": Ls,
                    "turn_sign": turn_sign,
                    "delta": delta,
                    "beta_s": beta_s,
                    "delta_c": delta_c,
                    "p_shift": p_shift,
                    "q_off": q_off,
                    "T": T,
                    "Lc": Lc,
                    "L_curve": L_curve,
                    "h_in": h_in,
                    "h_out": h_out,
                    "pi_xy": pts[idx + 1],
                }
            )

        if self.geometry_errors:
            self.total_length_m = sum(leg_lengths)
            return

        # Compute remaining straight tangent lengths along every leg
        station = 0.0
        for leg_idx in range(n_legs):
            t_prev = float(raw_curve_params[leg_idx - 1]["T"]) if leg_idx > 0 else 0.0
            t_next = float(raw_curve_params[leg_idx]["T"]) if leg_idx < len(raw_curve_params) else 0.0
            tan_len = leg_lengths[leg_idx] - t_prev - t_next
            if tan_len < -1e-6:
                self.geometry_errors.append(
                    f"Tangent overlap on leg {leg_idx}: leg={leg_lengths[leg_idx]:.2f} m < T_prev+T_next={t_prev+t_next:.2f} m."
                )
            tan_len_clamped = max(0.0, tan_len)
            between = 0 < leg_idx < n_legs - 1
            same_dir: bool | None = None
            if between:
                same_dir = raw_curve_params[leg_idx - 1]["turn_sign"] == raw_curve_params[leg_idx]["turn_sign"]

            self.tangents.append(
                HorizontalTangentInfo(
                    index=leg_idx,
                    start_station_m=station,
                    end_station_m=station + tan_len_clamped,
                    length_m=tan_len_clamped,
                    is_between_curves=between,
                    adjacent_same_direction=same_dir,
                )
            )
            station += tan_len_clamped

            if leg_idx < len(raw_curve_params):
                cp = raw_curve_params[leg_idx]
                pi_x, pi_y = cp["pi_xy"]  # type: ignore[misc]
                h_in = float(cp["h_in"])
                h_out = float(cp["h_out"])
                T = float(cp["T"])
                R = float(cp["R"])
                Ls = float(cp["Ls"])
                turn_sign = int(cp["turn_sign"])
                beta_s = float(cp["beta_s"])
                p_shift = float(cp["p_shift"])
                q_off = float(cp["q_off"])

                ts_x = pi_x - T * math.cos(h_in)
                ts_y = pi_y - T * math.sin(h_in)
                st_x = pi_x + T * math.cos(h_out)
                st_y = pi_y + T * math.sin(h_out)

                # Circular arc center in global frame using shift p & offset q from TS
                n_in_x = -turn_sign * math.sin(h_in)
                n_in_y = turn_sign * math.cos(h_in)
                cx = ts_x + q_off * math.cos(h_in) + (R + p_shift) * n_in_x
                cy = ts_y + q_off * math.sin(h_in) + (R + p_shift) * n_in_y

                # Vector from circle center to SC
                sc_local_x, sc_local_y, _ = clothoid_local_coords(Ls, R, Ls)
                sc_x = ts_x + sc_local_x * math.cos(h_in) + sc_local_y * n_in_x
                sc_y = ts_y + sc_local_x * math.sin(h_in) + sc_local_y * n_in_y
                sc_angle = math.atan2(sc_y - cy, sc_x - cx)

                ts_sta = station
                sc_sta = ts_sta + Ls
                cs_sta = sc_sta + float(cp["Lc"])
                st_sta = cs_sta + Ls

                self.curves.append(
                    HorizontalCurveGeometry(
                        index=leg_idx,
                        pi_xy=(float(pi_x), float(pi_y)),
                        radius_m=R,
                        spiral_len_m=Ls,
                        turn_sign=turn_sign,
                        delta_rad=float(cp["delta"]),
                        delta_deg=math.degrees(float(cp["delta"])),
                        beta_s_rad=beta_s,
                        delta_c_rad=float(cp["delta_c"]),
                        shift_p_m=p_shift,
                        tangent_offset_q_m=q_off,
                        tangent_dist_T_m=T,
                        circular_len_m=float(cp["Lc"]),
                        total_curve_len_m=float(cp["L_curve"]),
                        ts_station_m=ts_sta,
                        sc_station_m=sc_sta,
                        cs_station_m=cs_sta,
                        st_station_m=st_sta,
                        ts_xy=(ts_x, ts_y),
                        st_xy=(st_x, st_y),
                        in_heading_rad=h_in,
                        out_heading_rad=h_out,
                        circular_center_xy=(cx, cy),
                        sc_angle_from_center_rad=sc_angle,
                    )
                )
                station = st_sta

        self.total_length_m = station

    def evaluate_at_stations(self, stations: np.ndarray) -> HorizontalSample:
        """Evaluate `(x, y, heading_rad, curvature, element_type)` at arbitrary stations `s`."""
        if not self.is_geometrically_valid:
            raise ValueError(f"Cannot evaluate invalid HorizontalAlignment: {self.geometry_errors}")

        s_arr = np.asarray(stations, dtype=np.float64)
        x_out = np.full_like(s_arr, np.nan)
        y_out = np.full_like(s_arr, np.nan)
        hdg_out = np.full_like(s_arr, np.nan)
        curv_out = np.zeros_like(s_arr)
        elem_out = np.full(s_arr.shape, "TANGENT", dtype="U8")

        pts = [self.origin_xy] + [c.pi_xy for c in self.curves] + [self.dest_xy]

        for tan in self.tangents:
            mask = (s_arr >= tan.start_station_m - 1e-9) & (s_arr <= tan.end_station_m + 1e-9)
            if not np.any(mask):
                continue
            if tan.index == 0:
                start_xy = self.origin_xy
            else:
                start_xy = self.curves[tan.index - 1].st_xy
            h_vec = math.atan2(
                pts[tan.index + 1][1] - pts[tan.index][1],
                pts[tan.index + 1][0] - pts[tan.index][0],
            )
            ds_loc = np.clip(s_arr[mask] - tan.start_station_m, 0.0, tan.length_m)
            x_out[mask] = start_xy[0] + ds_loc * math.cos(h_vec)
            y_out[mask] = start_xy[1] + ds_loc * math.sin(h_vec)
            hdg_out[mask] = h_vec
            curv_out[mask] = 0.0
            elem_out[mask] = "TANGENT"

        for cv in self.curves:
            # Entry spiral TS -> SC
            if cv.spiral_len_m > 0.0:
                m_in = (s_arr >= cv.ts_station_m - 1e-9) & (s_arr <= cv.sc_station_m + 1e-9)
                if np.any(m_in):
                    l_in = np.clip(s_arr[m_in] - cv.ts_station_m, 0.0, cv.spiral_len_m)
                    xl, yl, beta = clothoid_local_coords(l_in, cv.radius_m, cv.spiral_len_m)
                    c_h, s_h = math.cos(cv.in_heading_rad), math.sin(cv.in_heading_rad)
                    n_x = -cv.turn_sign * s_h
                    n_y = cv.turn_sign * c_h
                    x_out[m_in] = cv.ts_xy[0] + xl * c_h + yl * n_x
                    y_out[m_in] = cv.ts_xy[1] + xl * s_h + yl * n_y
                    hdg_out[m_in] = cv.in_heading_rad + cv.turn_sign * beta
                    curv_out[m_in] = cv.turn_sign * (l_in / (cv.radius_m * cv.spiral_len_m))
                    elem_out[m_in] = "SPIRAL"

            # Circular arc SC -> CS
            if cv.circular_len_m > 0.0:
                m_cir = (s_arr >= cv.sc_station_m - 1e-9) & (s_arr <= cv.cs_station_m + 1e-9)
                if np.any(m_cir):
                    arc_l = np.clip(s_arr[m_cir] - cv.sc_station_m, 0.0, cv.circular_len_m)
                    theta = cv.sc_angle_from_center_rad + cv.turn_sign * (arc_l / cv.radius_m)
                    x_out[m_cir] = cv.circular_center_xy[0] + cv.radius_m * np.cos(theta)
                    y_out[m_cir] = cv.circular_center_xy[1] + cv.radius_m * np.sin(theta)
                    hdg_out[m_cir] = (
                        cv.in_heading_rad
                        + cv.turn_sign * (cv.beta_s_rad + arc_l / cv.radius_m)
                    )
                    curv_out[m_cir] = cv.turn_sign / cv.radius_m
                    elem_out[m_cir] = "CIRCLE"

            # Exit spiral CS -> ST (measured backwards from ST along reversed out_heading)
            if cv.spiral_len_m > 0.0:
                m_out = (s_arr >= cv.cs_station_m - 1e-9) & (s_arr <= cv.st_station_m + 1e-9)
                if np.any(m_out):
                    l_from_st = np.clip(cv.st_station_m - s_arr[m_out], 0.0, cv.spiral_len_m)
                    xl, yl, beta = clothoid_local_coords(l_from_st, cv.radius_m, cv.spiral_len_m)
                    rev_h = cv.out_heading_rad + math.pi
                    c_r, s_r = math.cos(rev_h), math.sin(rev_h)
                    # Note: reversing direction flips left/right normal sign
                    n_x = cv.turn_sign * s_r
                    n_y = -cv.turn_sign * c_r
                    x_out[m_out] = cv.st_xy[0] + xl * c_r + yl * n_x
                    y_out[m_out] = cv.st_xy[1] + xl * s_r + yl * n_y
                    hdg_out[m_out] = cv.out_heading_rad - cv.turn_sign * beta
                    curv_out[m_out] = cv.turn_sign * (l_from_st / (cv.radius_m * cv.spiral_len_m))
                    elem_out[m_out] = "SPIRAL"

        return HorizontalSample(
            s=s_arr,
            x=x_out,
            y=y_out,
            heading_rad=np.arctan2(np.sin(hdg_out), np.cos(hdg_out)),
            curvature=curv_out,
            element_type=elem_out,
        )

    def sample(self, ds: float = 20.0) -> HorizontalSample:
        """Sample alignment uniformly at step `ds` meters (including exact endpoint)."""
        if self.total_length_m <= 0.0:
            raise ValueError("Alignment total_length_m must be positive.")
        n_steps = max(1, int(math.floor(self.total_length_m / ds)))
        stations = np.arange(0, n_steps + 1, dtype=np.float64) * ds
        if stations[-1] < self.total_length_m - 1e-6:
            stations = np.append(stations, self.total_length_m)
        else:
            stations[-1] = self.total_length_m
        return self.evaluate_at_stations(stations)
