"""Corridor-frame 3D alignment codec and deterministic feasibility repair operators."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.geometry import (
    Alignment3D,
    HorizontalAlignment,
    HorizontalCurveSpec,
    VerticalAlignment,
    VerticalPVI,
    clothoid_local_coords,
)
from src.standards.spec_loader import (
    StandardProfile,
    aashto_min_spiral_length,
    min_superelevation_runoff_and_runout_m,
)
from src.terrain import CorridorTerrain, OSMConstraints

from .stage1_corridor import CorridorSeed


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _interp_max_grade_length(abs_grade_pct: float, table: dict[str, float]) -> float | None:
    if not table:
        return None
    pts = sorted((float(k), float(v)) for k, v in table.items())
    if abs_grade_pct < pts[0][0]:
        return None
    if abs_grade_pct >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        g0, l0 = pts[i]
        g1, l1 = pts[i + 1]
        if g0 <= abs_grade_pct <= g1:
            ratio = (abs_grade_pct - g0) / (g1 - g0) if g1 > g0 else 0.0
            return l0 + ratio * (l1 - l0)
    return pts[-1][1]


def _max_grade_for_length(seg_len_m: float, table: dict[str, float], hard_max: float) -> float:
    """Invert JTG Table 8.3.2 to find the steepest allowable grade for segment length `seg_len_m`."""
    if not table:
        return hard_max
    pts = sorted((float(k), float(v)) for k, v in table.items())
    if seg_len_m <= pts[-1][1]:
        return hard_max
    if seg_len_m >= pts[0][1]:
        return max(0.3, pts[0][0] - 0.05)
    for i in range(len(pts) - 1):
        g0, l0 = pts[i]
        g1, l1 = pts[i + 1]
        if l1 <= seg_len_m <= l0:
            ratio = (l0 - seg_len_m) / (l0 - l1) if l0 > l1 else 0.0
            return min(hard_max, g0 + ratio * (g1 - g0) - 0.06)
    return hard_max


class CorridorCodec:
    """Maps normalized chromosome `x in [0, 1]^D` <-> 3D highway alignment with optional repair."""

    def __init__(
        self,
        origin_xy: tuple[float, float],
        dest_xy: tuple[float, float],
        origin_elev_m: float,
        dest_elev_m: float,
        terrain: CorridorTerrain,
        profile: StandardProfile,
        n_h_pis: int = 7,
        n_v_pvis: int = 16,
        max_lateral_m: float = 5000.0,
        tunnel_cut_threshold_m: float = 30.0,
        bridge_fill_threshold_m: float = 20.0,
        osm: OSMConstraints | None = None,
    ) -> None:
        self.origin_xy = (float(origin_xy[0]), float(origin_xy[1]))
        self.dest_xy = (float(dest_xy[0]), float(dest_xy[1]))
        self.origin_elev_m = float(origin_elev_m)
        self.dest_elev_m = float(dest_elev_m)
        self.terrain = terrain
        self.profile = profile
        self.n_h_pis = n_h_pis
        self.n_v_pvis = n_v_pvis
        self.max_lateral_m = max_lateral_m
        self.tunnel_cut_threshold_m = tunnel_cut_threshold_m
        self.bridge_fill_threshold_m = float(bridge_fill_threshold_m)
        self.osm = osm

        o = np.asarray(self.origin_xy, dtype=np.float64)
        d = np.asarray(self.dest_xy, dtype=np.float64)
        chord = d - o
        self.chord_len_m = float(np.hypot(chord[0], chord[1]))
        self.u_hat = chord / max(self.chord_len_m, 1e-9)
        self.n_hat = np.array([-self.u_hat[1], self.u_hat[0]], dtype=np.float64)

        # Safe DEM interior bounds (250 m margin to prevent edge NaNs under wide cross-sections)
        self.dem_x_min = float(terrain.xs[0]) + 250.0
        self.dem_x_max = float(terrain.xs[-1]) - 250.0
        self.dem_y_min = float(terrain.ys[0]) + 250.0
        self.dem_y_max = float(terrain.ys[-1]) - 250.0

        # Dimension: 4*n_h_pis (u, n, r, s) + 3*n_v_pvis (tv, dz, k)
        self.dim = 4 * n_h_pis + 3 * n_v_pvis

        g2 = profile.group("G2")
        self.r_min = float(g2["min_radius_m"])
        self.r_max = 3000.0
        self.spiral_mandatory = bool(g2["spiral_mandatory"])
        self.ls_min = float(g2["min_spiral_length_m"])
        self.lc_min = float(g2["min_curve_length_m"])
        self.r_no_sup = float(g2["no_superelevation_radius_m"])
        self.enforce_sup = bool(g2.get("enforce_superelevation_runoff", False))
        self.small_rule = g2.get("small_deflection_rule") or {}

        g3 = profile.group("G3")
        self.min_same_tan = g3.get("min_same_dir_tangent_m")
        self.min_rev_tan = g3.get("min_reverse_dir_tangent_m")

        g4 = profile.group("G4")
        self.i_max_pct = float(g4["max_grade_pct"])
        self.lg_min = float(g4.get("min_grade_length_m") or 120.0)
        self.hard_max_len = bool(g4.get("is_max_grade_length_hard_constraint", False))
        self.grade_len_table = g4.get("max_grade_length_table_m") or {}
        self.downhill_limits = g4.get("jtg_table_8_3_5_downhill_limits") or []
        self.downhill_unconstrained_below = float(g4.get("downhill_unconstrained_below_pct") or 2.5)

        g5 = profile.group("G5")
        self.k_crest_min = float(g5["min_crest_K"])
        self.k_sag_min = float(g5["min_sag_K"])
        self.lv_min = float(g5["min_vertical_curve_length_m"])
        self.min_a_lv = float(g5.get("min_grade_change_for_lv_pct", 0.5))
        self.k_min_overall = min(self.k_crest_min, self.k_sag_min)
        self.k_max = 180.0

        g6 = profile.group("G6")
        self.tunnel_max_grade_pct = float(g6["tunnel_max_grade_pct"])
        self.tunnel_min_grade_pct = float(g6.get("tunnel_min_grade_pct") or 0.3)
        self.tun_exempt_len_m = float(g6.get("tunnel_short_exempt_length_m") or 100.0)
        self.bridge_max_grade_pct = float(g6["bridge_max_grade_pct"])
        self.bridge_min_len_m = float(g6.get("bridge_grade_min_length_m") or 30.0)
        self.portal_buf_m = float(g6.get("tunnel_portal_consistency_m") or 0.0)

    def _clamp_to_dem(self, x_val: float, y_val: float) -> tuple[float, float]:
        return (
            float(np.clip(x_val, self.dem_x_min, self.dem_x_max)),
            float(np.clip(y_val, self.dem_y_min, self.dem_y_max)),
        )

    def _ordered_positions(self, fracs: np.ndarray, lo: float, hi: float, min_gap: float) -> np.ndarray:
        """Map `fracs in [0, 1]` to strictly ordered values in `[lo, hi]` with `>= min_gap`."""
        n = len(fracs)
        usable = max(1e-6, (hi - lo) - (n - 1) * min_gap)
        sorted_f = np.sort(np.clip(fracs, 0.0, 1.0))
        return lo + sorted_f * usable + np.arange(n) * min_gap

    def encode_from_seed(
        self,
        seed: CorridorSeed,
        rng: np.random.Generator,
        lateral_jitter_m: float = 0.0,
        dz_jitter_m: float = 0.0,
        dz_bias_m: float = 0.0,
        vertical_mode: str = "terrain",
    ) -> np.ndarray:
        """Encode a Stage 1 `CorridorSeed` into normalized chromosome `x in [0, 1]^D`."""
        x = np.full(self.dim, 0.5, dtype=np.float64)
        o = np.asarray(self.origin_xy, dtype=np.float64)

        nh = self.n_h_pis
        u_lo, u_hi = 0.06, 0.94
        u_gap = min(0.06, 0.70 / max(1, nh))
        usable_u = max(1e-6, (u_hi - u_lo) - (nh - 1) * u_gap)

        pis = seed.pi_xy_list[:nh]
        u_raw = []
        n_raw = []
        for idx, pt in enumerate(pis):
            rel = np.asarray(pt, dtype=np.float64) - o
            u_val = float(np.dot(rel, self.u_hat) / max(self.chord_len_m, 1e-9))
            n_val = float(np.dot(rel, self.n_hat))
            if lateral_jitter_m > 0.0:
                n_val += float(rng.normal(0.0, lateral_jitter_m))
            u_raw.append(u_val)
            n_raw.append(n_val)

        # Invert ordered mapping approximately
        u_arr = np.clip(np.sort(u_raw), u_lo, u_hi)
        for i in range(nh):
            f_u = (u_arr[i] - u_lo - i * u_gap) / usable_u
            x[i] = float(np.clip(f_u, 0.0, 1.0))
            f_n = (n_raw[i] + self.max_lateral_m) / (2.0 * self.max_lateral_m)
            x[nh + i] = float(np.clip(f_n, 0.02, 0.98))
            # Moderate initial radius & spiral
            x[2 * nh + i] = float(rng.uniform(0.20, 0.55))
            x[3 * nh + i] = float(rng.uniform(0.15, 0.45)) if self.spiral_mandatory else 0.20

        # Vertical genes: either terrain-hugging ("terrain") or uniform O-D chord ("chord")
        nv = self.n_v_pvis
        v_base = 4 * nh
        f_s = (np.arange(nv, dtype=np.float64) + 0.5) / nv
        if vertical_mode == "chord":
            pts_poly = np.asarray([self.origin_xy] + list(pis) + [self.dest_xy], dtype=np.float64)
            diffs_poly = np.diff(pts_poly, axis=0)
            cum_s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs_poly[:, 0], diffs_poly[:, 1]))])
            px = np.interp(f_s * cum_s[-1], cum_s, pts_poly[:, 0])
            py = np.interp(f_s * cum_s[-1], cum_s, pts_poly[:, 1])
            zg_raw = np.asarray(self.terrain.sample_elevation(px, py), dtype=np.float64)
            zg_raw = np.nan_to_num(zg_raw, nan=0.5 * (self.origin_elev_m + self.dest_elev_m))
            z_chord = self.origin_elev_m + f_s * (self.dest_elev_m - self.origin_elev_m)
        else:
            zg_raw = np.zeros(nv, dtype=np.float64)
            z_chord = np.zeros(nv, dtype=np.float64)

        for m in range(nv):
            x[v_base + m] = float(f_s[m])
            if vertical_mode == "chord":
                dz_target = float(z_chord[m] - zg_raw[m]) + dz_bias_m + float(rng.normal(0.0, max(1.0, dz_jitter_m)))
            else:
                dz_target = dz_bias_m + float(rng.normal(0.0, max(1.0, dz_jitter_m)))
            x[v_base + nv + m] = float(np.clip((dz_target + 120.0) / 180.0, 0.01, 0.99))
            x[v_base + 2 * nv + m] = float(rng.uniform(0.15, 0.45))

        return x

    def _compute_curve_T(self, R: float, Ls: float, delta: float) -> tuple[float, float, float]:
        beta_s = Ls / (2.0 * R) if Ls > 0.0 else 0.0
        xl, yl, _ = clothoid_local_coords(Ls, R, Ls)
        p_shift = yl - R * (1.0 - math.cos(beta_s))
        q_off = xl - R * math.sin(beta_s)
        T = (R + p_shift) * math.tan(delta / 2.0) + q_off
        Lc = max(0.0, R * (delta - 2.0 * beta_s))
        return T, Lc + 2.0 * Ls, delta - 2.0 * beta_s

    def _build_horizontal(self, x: np.ndarray, apply_repair: bool) -> HorizontalAlignment:
        nh = self.n_h_pis
        u_fracs = x[0:nh]
        n_fracs = x[nh : 2 * nh]
        r_fracs = np.clip(x[2 * nh : 3 * nh], 0.0, 1.0)
        s_fracs = np.clip(x[3 * nh : 4 * nh], 0.0, 1.0)

        u_gap = min(0.06, 0.70 / max(1, nh))
        u_vals = self._ordered_positions(u_fracs, 0.06, 0.94, min_gap=u_gap)
        n_vals = -self.max_lateral_m + np.clip(n_fracs, 0.0, 1.0) * (2.0 * self.max_lateral_m)

        o_vec = np.asarray(self.origin_xy, dtype=np.float64)
        pi_list: list[tuple[float, float]] = []
        for u, lat in zip(u_vals, n_vals):
            xy = o_vec + (u * self.chord_len_m) * self.u_hat + lat * self.n_hat
            pi_list.append(self._clamp_to_dem(float(xy[0]), float(xy[1])))

        radii = self.r_min * ((self.r_max / self.r_min) ** r_fracs)
        spirals = np.zeros(nh, dtype=np.float64)
        for i in range(nh):
            if self.spiral_mandatory:
                spirals[i] = self.ls_min + s_fracs[i] * (160.0 - self.ls_min)
            elif s_fracs[i] >= 0.5:
                ls_req = aashto_min_spiral_length(float(radii[i]), speed_kmh=80.0)
                spirals[i] = ls_req + (s_fracs[i] - 0.5) * 2.0 * (140.0 - ls_req)

        if not apply_repair:
            specs = [
                HorizontalCurveSpec(pi_xy=pi_list[i], radius_m=float(radii[i]), spiral_len_m=float(spirals[i]))
                for i in range(nh)
            ]
            return HorizontalAlignment(self.origin_xy, self.dest_xy, specs)

        # --- Horizontal Geometric & G2/G3 Repair ---
        # Drop near-collinear PIs (< 1.2 deg) and extreme mainline hairpin U-turns (> 100 deg)
        active_indices: list[int] = list(range(nh))
        changed = True
        while changed and len(active_indices) > 0:
            changed = False
            cur_pts = [self.origin_xy] + [pi_list[idx] for idx in active_indices] + [self.dest_xy]
            cur_hdgs = [
                math.atan2(cur_pts[i + 1][1] - cur_pts[i][1], cur_pts[i + 1][0] - cur_pts[i][0])
                for i in range(len(cur_pts) - 1)
            ]
            worst_hairpin_pos = -1
            worst_hairpin_deg = 100.0
            for pos in range(len(active_indices)):
                d_deg = math.degrees(abs(_wrap_angle(cur_hdgs[pos + 1] - cur_hdgs[pos])))
                if d_deg < 1.2:
                    active_indices.pop(pos)
                    changed = True
                    break
                if d_deg > worst_hairpin_deg:
                    worst_hairpin_deg = d_deg
                    worst_hairpin_pos = pos
            if not changed and worst_hairpin_pos >= 0:
                active_indices.pop(worst_hairpin_pos)
                changed = True

        if not active_indices:
            return HorizontalAlignment(self.origin_xy, self.dest_xy, [])

        def _req_curve_len_for_deg(d_deg: float) -> float:
            req_lc = self.lc_min
            sr = self.small_rule
            if "threshold_deg" in sr and d_deg <= float(sr["threshold_deg"]) + 1e-9:
                req_lc = float(sr["min_length_m"])
                num = float(sr.get("formula_numerator") or 0.0)
                if num > 0.0:
                    eff_d = max(d_deg, float(sr["clamp_min_deg"]))
                    req_lc = max(req_lc, num / eff_d)
            elif "base_deg" in sr and d_deg <= float(sr["base_deg"]) + 1e-9:
                req_lc = max(
                    float(sr["min_length_m"]),
                    float(sr["base_length_m"]) + float(sr["increment_per_deg_m"]) * (float(sr["base_deg"]) - d_deg),
                )
            return req_lc

        def _req_spiral_for_r(R_val: float) -> float:
            if not self.spiral_mandatory or R_val >= self.r_no_sup - 1e-6:
                return 0.0
            req_ls = self.ls_min
            if self.enforce_sup:
                l_r, _ = min_superelevation_runoff_and_runout_m(R_val, self.profile)
                req_ls = max(req_ls, l_r)
            return req_ls

        def _fit_radii_and_tangents(
            sub_pts: list[tuple[float, float]],
            sub_r_raw: np.ndarray,
            sub_s_raw: np.ndarray,
        ) -> tuple[HorizontalAlignment, np.ndarray, np.ndarray, list[float]]:
            sub_m = len(sub_pts) - 2
            sub_legs = [math.hypot(sub_pts[k + 1][0] - sub_pts[k][0], sub_pts[k + 1][1] - sub_pts[k][1]) for k in range(sub_m + 1)]
            sub_hdgs = [math.atan2(sub_pts[k + 1][1] - sub_pts[k][1], sub_pts[k + 1][0] - sub_pts[k][0]) for k in range(sub_m + 1)]
            sub_deltas: list[float] = []
            sub_turns: list[int] = []
            for k in range(sub_m):
                sd = _wrap_angle(sub_hdgs[k + 1] - sub_hdgs[k])
                sub_deltas.append(abs(sd))
                sub_turns.append(1 if sd >= 0 else -1)

            r_arr = sub_r_raw.copy()
            ls_arr = sub_s_raw.copy()

            def _bound_one(i_c: int, target_R: float, target_Ls: float) -> tuple[float, float]:
                d_rad = sub_deltas[i_c]
                d_deg = math.degrees(d_rad)
                R_val = max(self.r_min, target_R)
                Ls_val = max(0.0, target_Ls)
                for _ in range(3):
                    if self.spiral_mandatory and R_val < self.r_no_sup - 1e-6:
                        req_ls = _req_spiral_for_r(R_val)
                        Ls_val = max(Ls_val, req_ls)
                        if Ls_val > 0.80 * R_val * d_rad:
                            R_val = max(R_val, Ls_val / max(0.80 * d_rad, 1e-4))
                        Ls_val = min(max(Ls_val, req_ls), max(req_ls, 0.80 * R_val * d_rad))
                    elif not self.spiral_mandatory and Ls_val > 1e-6:
                        ls_req = aashto_min_spiral_length(R_val, speed_kmh=80.0)
                        Ls_val = max(Ls_val, ls_req) if ls_req <= 0.80 * R_val * d_rad else 0.0
                    else:
                        Ls_val = 0.0
                    req_lc = _req_curve_len_for_deg(d_deg)
                    _, cur_L, _ = self._compute_curve_T(R_val, Ls_val, d_rad)
                    if cur_L < req_lc:
                        R_val = max(R_val, (req_lc - Ls_val) / max(d_rad, 1e-4))
                return R_val, Ls_val

            for k in range(sub_m):
                r_arr[k], ls_arr[k] = _bound_one(k, float(r_arr[k]), float(ls_arr[k]))

            for _ in range(5):
                changed_t = False
                for leg_idx in range(sub_m + 1):
                    req_tan = 10.0
                    if 0 < leg_idx < sub_m:
                        same_dir = sub_turns[leg_idx - 1] == sub_turns[leg_idx]
                        if same_dir and self.min_same_tan is not None:
                            req_tan = float(self.min_same_tan) + 5.0
                        elif not same_dir:
                            if self.min_rev_tan is not None:
                                req_tan = float(self.min_rev_tan) + 5.0
                            elif self.enforce_sup:
                                l_r1, l_t1 = min_superelevation_runoff_and_runout_m(float(r_arr[leg_idx - 1]), self.profile)
                                l_r2, l_t2 = min_superelevation_runoff_and_runout_m(float(r_arr[leg_idx]), self.profile)
                                n1 = max(0.0, 0.67 * l_r1 + l_t1 - float(ls_arr[leg_idx - 1])) if l_r1 > 0.0 else 0.0
                                n2 = max(0.0, 0.67 * l_r2 + l_t2 - float(ls_arr[leg_idx])) if l_r2 > 0.0 else 0.0
                                req_tan = max(10.0, n1 + n2 + 5.0)
                    T_prev = self._compute_curve_T(float(r_arr[leg_idx - 1]), float(ls_arr[leg_idx - 1]), sub_deltas[leg_idx - 1])[0] if leg_idx > 0 else 0.0
                    T_next = self._compute_curve_T(float(r_arr[leg_idx]), float(ls_arr[leg_idx]), sub_deltas[leg_idx])[0] if leg_idx < sub_m else 0.0
                    avail = sub_legs[leg_idx] - req_tan
                    if T_prev + T_next > avail and avail > 20.0:
                        ratio = max(0.25, avail / max(T_prev + T_next, 1e-6))
                        if leg_idx > 0:
                            new_r, new_ls = _bound_one(leg_idx - 1, float(r_arr[leg_idx - 1]) * ratio, 0.0 if not self.spiral_mandatory else float(ls_arr[leg_idx - 1]))
                            if abs(new_r - r_arr[leg_idx - 1]) > 1e-3 or abs(new_ls - ls_arr[leg_idx - 1]) > 1e-3:
                                r_arr[leg_idx - 1], ls_arr[leg_idx - 1] = new_r, new_ls
                                changed_t = True
                        if leg_idx < sub_m:
                            new_r, new_ls = _bound_one(leg_idx, float(r_arr[leg_idx]) * ratio, 0.0 if not self.spiral_mandatory else float(ls_arr[leg_idx]))
                            if abs(new_r - r_arr[leg_idx]) > 1e-3 or abs(new_ls - ls_arr[leg_idx]) > 1e-3:
                                r_arr[leg_idx], ls_arr[leg_idx] = new_r, new_ls
                                changed_t = True
                if not changed_t:
                    break

            sub_specs = [
                HorizontalCurveSpec(pi_xy=sub_pts[k + 1], radius_m=float(r_arr[k]), spiral_len_m=float(ls_arr[k]))
                for k in range(sub_m)
            ]
            return HorizontalAlignment(self.origin_xy, self.dest_xy, sub_specs), r_arr, ls_arr, sub_deltas

        # Run fit + targeted PI-drop loop for tangent/G3/geometric feasibility
        work_indices = list(active_indices)
        h_out, _, _, _ = _fit_radii_and_tangents(
            [self.origin_xy] + [pi_list[i] for i in work_indices] + [self.dest_xy],
            np.array([max(self.r_min, float(radii[i])) for i in work_indices], dtype=np.float64),
            np.array([float(spirals[i]) for i in work_indices], dtype=np.float64),
        )
        for _ in range(len(work_indices)):
            if h_out.is_geometrically_valid:
                # Reject any post-drop hairpin U-turn (> 100 deg)
                hairpin_drop = max(
                    (c_i for c_i, cv_i in enumerate(h_out.curves) if cv_i.delta_deg > 100.0),
                    key=lambda c_i: h_out.curves[c_i].delta_deg,
                    default=None,
                )
                if hairpin_drop is not None and len(work_indices) > 1:
                    work_indices.pop(hairpin_drop)
                    h_out, _, _, _ = _fit_radii_and_tangents(
                        [self.origin_xy] + [pi_list[i] for i in work_indices] + [self.dest_xy],
                        np.array([max(self.r_min, float(radii[i])) for i in work_indices], dtype=np.float64),
                        np.array([float(spirals[i]) for i in work_indices], dtype=np.float64),
                    )
                    continue
                # Check G3 tangent shortages (6V / 2V / AASHTO superelevation transition)
                bad_g3_drop: int | None = None
                for tan in h_out.tangents:
                    if not tan.is_between_curves:
                        continue
                    c_p = h_out.curves[tan.index - 1]
                    c_n = h_out.curves[tan.index]
                    violates_tan = False
                    if tan.adjacent_same_direction is True and self.min_same_tan is not None:
                        violates_tan = tan.length_m < float(self.min_same_tan) - 1e-4
                    elif tan.adjacent_same_direction is False:
                        if self.min_rev_tan is not None:
                            is_s = tan.length_m <= 1e-3 and c_p.spiral_len_m >= self.ls_min - 1e-6 and c_n.spiral_len_m >= self.ls_min - 1e-6
                            violates_tan = (not is_s) and tan.length_m < float(self.min_rev_tan) - 1e-4
                        elif self.enforce_sup:
                            lr1, lt1 = min_superelevation_runoff_and_runout_m(c_p.radius_m, self.profile)
                            lr2, lt2 = min_superelevation_runoff_and_runout_m(c_n.radius_m, self.profile)
                            req_s = (max(0.0, 0.67 * lr1 + lt1 - c_p.spiral_len_m) if lr1 > 0 else 0.0) + (max(0.0, 0.67 * lr2 + lt2 - c_n.spiral_len_m) if lr2 > 0 else 0.0)
                            violates_tan = req_s > 1e-3 and tan.length_m < req_s - 1e-4
                    if violates_tan and len(work_indices) > 1:
                        # Drop the adjacent PI with smaller deflection angle
                        bad_g3_drop = (tan.index - 1) if c_p.delta_rad <= c_n.delta_rad else tan.index
                        break
                if bad_g3_drop is None:
                    break
                work_indices.pop(bad_g3_drop)
            else:
                # Drop ONLY an offending PI (tangent/spiral overlap)
                cur_specs = h_out.curve_specs
                cur_pts = [self.origin_xy] + [s.pi_xy for s in cur_specs] + [self.dest_xy]
                cur_legs = [math.hypot(cur_pts[k + 1][0] - cur_pts[k][0], cur_pts[k + 1][1] - cur_pts[k][1]) for k in range(len(cur_specs) + 1)]
                cur_hdgs = [math.atan2(cur_pts[k + 1][1] - cur_pts[k][1], cur_pts[k + 1][0] - cur_pts[k][0]) for k in range(len(cur_specs) + 1)]
                cur_T: list[float] = []
                spiral_bad: list[int] = []
                for k, sp in enumerate(cur_specs):
                    d_k = abs(_wrap_angle(cur_hdgs[k + 1] - cur_hdgs[k]))
                    t_k, _, dc_k = self._compute_curve_T(sp.radius_m, sp.spiral_len_m, d_k)
                    cur_T.append(t_k)
                    if dc_k < -1e-6 or d_k < 1e-4:
                        spiral_bad.append(k)
                if spiral_bad:
                    drop_pos = spiral_bad[0]
                else:
                    worst_leg = 0
                    worst_exc = -1e9
                    for leg_k in range(len(cur_specs) + 1):
                        need = (cur_T[leg_k - 1] if leg_k > 0 else 0.0) + (cur_T[leg_k] if leg_k < len(cur_specs) else 0.0)
                        if need - cur_legs[leg_k] > worst_exc:
                            worst_exc = need - cur_legs[leg_k]
                            worst_leg = leg_k
                    drop_pos = 0 if worst_leg == 0 else (len(cur_specs) - 1 if worst_leg == len(cur_specs) else (worst_leg - 1 if cur_T[worst_leg - 1] >= cur_T[worst_leg] else worst_leg))
                work_indices.pop(drop_pos)

            if not work_indices:
                h_out = HorizontalAlignment(self.origin_xy, self.dest_xy, [])
                break
            h_out, _, _, _ = _fit_radii_and_tangents(
                [self.origin_xy] + [pi_list[i] for i in work_indices] + [self.dest_xy],
                np.array([max(self.r_min, float(radii[i])) for i in work_indices], dtype=np.float64),
                np.array([float(spirals[i]) for i in work_indices], dtype=np.float64),
            )
        return h_out

    def _project_grade_polytope(
        self,
        stations: np.ndarray,
        z_nodes: np.ndarray,
        seg_max_grades_dec: np.ndarray,
    ) -> np.ndarray:
        """Exact forward-backward projection with proportional capacity-deficit distribution."""
        z = z_nodes.copy()
        n = len(z)
        z[0] = self.origin_elev_m
        z[-1] = self.dest_elev_m
        eff_g = seg_max_grades_dec
        seg_ds = np.diff(stations)
        max_cap = float(np.sum(seg_max_grades_dec * seg_ds))
        od_drop = abs(self.dest_elev_m - self.origin_elev_m)
        if max_cap > 1e-6 and max_cap < od_drop * 1.002:
            eff_g = np.minimum(self.i_max_pct / 100.0, seg_max_grades_dec * (od_drop * 1.005 / max_cap))
        for _ in range(3):
            # Forward clamp from fixed origin
            for i in range(1, n - 1):
                ds = stations[i] - stations[i - 1]
                g_lim = eff_g[i - 1]
                z[i] = float(np.clip(z[i], z[i - 1] - g_lim * ds, z[i - 1] + g_lim * ds))
            # Backward clamp from fixed destination
            for i in range(n - 2, 0, -1):
                ds = stations[i + 1] - stations[i]
                g_lim = eff_g[i]
                z[i] = float(np.clip(z[i], z[i + 1] - g_lim * ds, z[i + 1] + g_lim * ds))
        return z

    def _build_vertical(
        self,
        x: np.ndarray,
        h_align: HorizontalAlignment,
        apply_repair: bool,
    ) -> VerticalAlignment:
        nh = self.n_h_pis
        nv = self.n_v_pvis
        v_base = 4 * nh
        tv_fracs = x[v_base : v_base + nv]
        dz_fracs = np.clip(x[v_base + nv : v_base + 2 * nv], 0.0, 1.0)
        k_fracs = np.clip(x[v_base + 2 * nv : v_base + 3 * nv], 0.0, 1.0)

        L_total = h_align.total_length_m
        min_gap = max(self.lg_min + 20.0, 220.0) if apply_repair else 120.0
        lo = max(self.lg_min + 20.0, 0.04 * L_total)
        hi = min(L_total - self.lg_min - 20.0, 0.96 * L_total)
        if hi <= lo + (nv - 1) * min_gap:
            pvi_s = np.linspace(0.08 * L_total, 0.92 * L_total, nv)
        else:
            pvi_s = self._ordered_positions(tv_fracs, lo, hi, min_gap=min_gap)

        # Sample smoothed ground elevation along the decoded horizontal alignment at PVI stations
        dense_s = np.linspace(0.0, L_total, max(100, int(L_total / 20.0)))
        if h_align.is_geometrically_valid:
            h_dense = h_align.evaluate_at_stations(dense_s)
            hx_dense, hy_dense = h_dense.x, h_dense.y
        else:
            # Fallback polyline sampling along PI legs when unrepaired baseline has geometric overlaps
            pts_poly = np.array([h_align.origin_xy] + [c.pi_xy for c in h_align.curve_specs] + [h_align.dest_xy])
            diffs = np.diff(pts_poly, axis=0)
            cum_s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
            s_scaled = dense_s * (cum_s[-1] / max(L_total, 1e-6))
            hx_dense = np.interp(s_scaled, cum_s, pts_poly[:, 0])
            hy_dense = np.interp(s_scaled, cum_s, pts_poly[:, 1])
        z_ground_dense = np.asarray(self.terrain.sample_elevation(hx_dense, hy_dense), dtype=np.float64)
        z_smooth = gaussian_filter1d(np.nan_to_num(z_ground_dense, nan=self.origin_elev_m), sigma=8.0)
        z_ground_pvi = np.interp(pvi_s, dense_s, z_smooth)
        if self.osm is not None:
            cached_water, _, _, cached_cross = self.osm.sample_masks(hx_dense, hy_dense)
        else:
            cached_water = np.zeros_like(z_ground_dense, dtype=np.uint8)
            cached_cross = np.zeros_like(z_ground_dense, dtype=np.uint8)

        dz_offsets = -120.0 + dz_fracs * 180.0
        z_pvi_raw = z_ground_pvi + dz_offsets
        k_vals = self.k_min_overall + k_fracs * (self.k_max - self.k_min_overall)

        if not apply_repair:
            pvis = [
                VerticalPVI(station_m=float(pvi_s[m]), elev_m=float(z_pvi_raw[m]), k_value_m_per_pct=float(k_vals[m]))
                for m in range(nv)
            ]
            return VerticalAlignment(self.origin_elev_m, self.dest_elev_m, L_total, pvis)

        # --- Vertical Grade-Polytope, OSM Clearance, Portal & K/Overlap Repair ---
        stations = np.concatenate([[0.0], pvi_s, [L_total]])
        z_nodes = np.concatenate([[self.origin_elev_m], z_pvi_raw, [self.dest_elev_m]])
        n_segs = len(stations) - 1
        seg_lens = np.diff(stations)

        seg_max_g = np.full(n_segs, (self.i_max_pct - 0.05) / 100.0, dtype=np.float64)
        if self.hard_max_len:
            for idx in range(n_segs):
                seg_max_g[idx] = _max_grade_for_length(float(seg_lens[idx]), self.grade_len_table, self.i_max_pct - 0.05) / 100.0

        z_nodes = self._project_grade_polytope(stations, z_nodes, seg_max_g)

        def _apply_osm_clearance_lift(cur_stations: np.ndarray, cur_z: np.ndarray, cur_seg_lens: np.ndarray, cur_max_g: np.ndarray) -> np.ndarray:
            if self.osm is None:
                return cur_z
            req_clear = np.zeros_like(z_ground_dense)
            req_clear = np.where(cached_water == 2, np.maximum(req_clear, 9.2), req_clear)
            req_clear = np.where(cached_cross == 1, np.maximum(req_clear, 8.2), req_clear)
            req_clear = np.where(cached_cross == 2, np.maximum(req_clear, 10.2), req_clear)
            if not np.any(req_clear > 0.0):
                return cur_z
            for _ in range(2):
                z_at_dense = np.interp(dense_s, cur_stations, cur_z)
                need_mask = (req_clear > 0.0) & ((z_at_dense - z_ground_dense) > -30.0)
                deficit = np.where(need_mask, (z_ground_dense + req_clear) - z_at_dense, 0.0)
                if not np.any(deficit > 0.0):
                    break
                node_lift = np.zeros_like(cur_z)
                for idx in range(n_segs):
                    mask_seg = (dense_s >= cur_stations[idx]) & (dense_s <= cur_stations[idx + 1]) & (deficit > 0.0)
                    if not np.any(mask_seg):
                        continue
                    t_seg = (dense_s[mask_seg] - cur_stations[idx]) / max(float(cur_seg_lens[idx]), 1e-6)
                    d_seg = deficit[mask_seg]
                    if idx >= 1 and idx + 1 <= nv:
                        max_d = float(np.max(d_seg))
                        node_lift[idx] = max(node_lift[idx], max_d)
                        node_lift[idx + 1] = max(node_lift[idx + 1], max_d)
                    elif idx == 0 and nv >= 1:
                        node_lift[1] = max(node_lift[1], float(np.max(d_seg / np.maximum(t_seg, 0.2))))
                    elif idx + 1 == nv + 1 and nv >= 1:
                        node_lift[nv] = max(node_lift[nv], float(np.max(d_seg / np.maximum(1.0 - t_seg, 0.2))))
                if np.any(node_lift > 0.0):
                    cur_z = self._project_grade_polytope(cur_stations, cur_z + node_lift, cur_max_g)
            return cur_z

        def _cap_structure_grades(cur_stations: np.ndarray, cur_z: np.ndarray, cur_seg_lens: np.ndarray) -> np.ndarray:
            g_lim = np.full(n_segs, (self.i_max_pct - 0.05) / 100.0, dtype=np.float64)
            if self.hard_max_len:
                for idx in range(n_segs):
                    g_lim[idx] = _max_grade_for_length(float(cur_seg_lens[idx]), self.grade_len_table, self.i_max_pct - 0.05) / 100.0
            z_at_dense = np.interp(dense_s, cur_stations, cur_z)
            if self.tunnel_max_grade_pct < self.i_max_pct - 0.1:
                in_tun = (z_at_dense - z_ground_dense) < -self.tunnel_cut_threshold_m
                if np.any(in_tun):
                    tun_cap = (self.tunnel_max_grade_pct - 0.08) / 100.0
                    for idx in range(n_segs):
                        mask_seg = (dense_s >= cur_stations[idx]) & (dense_s <= cur_stations[idx + 1])
                        if np.sum(in_tun & mask_seg) >= 2:
                            g_lim[idx] = min(g_lim[idx], tun_cap)
            if self.bridge_max_grade_pct < self.i_max_pct - 0.1:
                if self.osm is not None:
                    is_br = ((z_at_dense - z_ground_dense) > self.bridge_fill_threshold_m) | (cached_water == 2) | ((cached_cross > 0) & ((z_at_dense - z_ground_dense) > -5.0))
                else:
                    is_br = (z_at_dense - z_ground_dense) > self.bridge_fill_threshold_m
                if np.any(is_br):
                    br_cap = (self.bridge_max_grade_pct - 0.05) / 100.0
                    min_pts = max(2, int(round(self.bridge_min_len_m / 20.0)))
                    for idx in range(n_segs):
                        mask_seg = (dense_s >= cur_stations[idx]) & (dense_s <= cur_stations[idx + 1])
                        if np.sum(is_br & mask_seg) >= min_pts:
                            g_lim[idx] = min(g_lim[idx], br_cap)
            return g_lim

        def _enforce_g4_limits(
            cur_stations: np.ndarray,
            cur_z: np.ndarray,
            cur_seg_lens: np.ndarray,
            cur_max_g: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            if not self.hard_max_len:
                return cur_z, cur_max_g
            from src.standards.spec_loader import _interpolate_table_8_3_5

            req_od_drop = abs(self.dest_elev_m - self.origin_elev_m)
            for _ in range(18):
                changed_g4 = False
                seg_g_pct = np.diff(cur_z) / np.maximum(cur_seg_lens, 1e-6) * 100.0
                for dir_sign in (1.0, -1.0):
                    seq = list(range(n_segs)) if dir_sign > 0 else list(range(n_segs - 1, -1, -1))
                    pos = 0
                    while pos < n_segs:
                        idx0 = seq[pos]
                        if dir_sign * seg_g_pct[idx0] > 3.0 + 1e-6:
                            j_pos = pos + 1
                            while j_pos < n_segs and dir_sign * seg_g_pct[seq[j_pos]] > 0.0:
                                idx_j = seq[j_pos]
                                if dir_sign * seg_g_pct[idx_j] <= 3.0 + 1e-6 and cur_seg_lens[idx_j] > 200.0 + 1e-6:
                                    break
                                j_pos += 1
                            if j_pos - pos > 1:
                                run_idxs = seq[pos:j_pos]
                                cum_r = sum(
                                    float(cur_seg_lens[k]) / (_interp_max_grade_length(abs(float(seg_g_pct[k])), self.grade_len_table) or 1100.0)
                                    for k in run_idxs
                                )
                                if cum_r > 0.98:
                                    cands_r = [k for k in run_idxs if cur_seg_lens[k] > 205.0 and cur_max_g[k] > 0.0292]
                                    if cands_r:
                                        pick_k = max(cands_r, key=lambda k: float(cur_seg_lens[k]))
                                        test_max = cur_max_g.copy()
                                        test_max[pick_k] = min(test_max[pick_k], 0.0290)
                                        if float(np.sum(test_max * cur_seg_lens)) >= req_od_drop * 1.005:
                                            cur_max_g = test_max
                                            cur_z = self._project_grade_polytope(cur_stations, cur_z, cur_max_g)
                                            changed_g4 = True
                                            break
                            pos = j_pos
                        else:
                            pos += 1
                    if changed_g4:
                        break
                if not changed_g4 and self.downhill_limits:
                    seg_g_pct = np.diff(cur_z) / np.maximum(cur_seg_lens, 1e-6) * 100.0
                    for dir_sign in (1.0, -1.0):
                        seq = list(range(n_segs)) if dir_sign > 0 else list(range(n_segs - 1, -1, -1))
                        pos = 0
                        while pos < n_segs:
                            idx0 = seq[pos]
                            if dir_sign * seg_g_pct[idx0] < -1e-6:
                                j_end = pos
                                while j_end < n_segs and dir_sign * seg_g_pct[seq[j_end]] < -1e-6:
                                    j_end += 1
                                for a in range(pos, j_end):
                                    sub_len = 0.0
                                    sub_drop = 0.0
                                    for b in range(a, j_end):
                                        k_seg = seq[b]
                                        sub_len += float(cur_seg_lens[k_seg])
                                        sub_drop += -(dir_sign * float(cur_z[k_seg + 1] - cur_z[k_seg]))
                                        avg_d = (sub_drop / sub_len * 100.0) if sub_len > 0.0 else 0.0
                                        if avg_d < self.downhill_unconstrained_below:
                                            continue
                                        m_len_km, m_dh = _interpolate_table_8_3_5(avg_d, self.downhill_limits)
                                        if sub_len / 1000.0 > m_len_km - 1e-4 or sub_drop > m_dh - 1e-2:
                                            sub_idxs = seq[a : b + 1]
                                            steep_k = max(sub_idxs, key=lambda kk: abs(float(seg_g_pct[kk])))
                                            if cur_max_g[steep_k] > 0.0246:
                                                test_max = cur_max_g.copy()
                                                test_max[steep_k] = max(0.0245, test_max[steep_k] * 0.85)
                                                if float(np.sum(test_max * cur_seg_lens)) >= req_od_drop * 1.005:
                                                    cur_max_g = test_max
                                                    cur_z = self._project_grade_polytope(cur_stations, cur_z, cur_max_g)
                                                    changed_g4 = True
                                                    break
                                    if changed_g4:
                                        break
                                pos = j_end
                            else:
                                pos += 1
                            if changed_g4:
                                break
                        if changed_g4:
                            break
                if not changed_g4:
                    break
            return cur_z, cur_max_g

        def _enforce_tunnel_min_grade(
            cur_stations: np.ndarray,
            cur_z: np.ndarray,
            cur_seg_lens: np.ndarray,
            cur_max_g: np.ndarray,
        ) -> np.ndarray:
            z_at_d = np.interp(dense_s, cur_stations, cur_z)
            in_tun_l = (z_at_d - z_ground_dense) < -self.tunnel_cut_threshold_m
            if not np.any(in_tun_l):
                return cur_z
            min_tun_g = (self.tunnel_min_grade_pct + 0.06) / 100.0
            for idx in range(n_segs):
                mask_seg = (dense_s >= cur_stations[idx]) & (dense_s <= cur_stations[idx + 1])
                if np.sum(in_tun_l & mask_seg) * 20.0 >= max(60.0, self.tun_exempt_len_m):
                    g_seg = (cur_z[idx + 1] - cur_z[idx]) / max(float(cur_seg_lens[idx]), 1e-6)
                    if abs(g_seg) < min_tun_g:
                        sign_g = 1.0 if g_seg >= 0.0 else -1.0
                        need_dz = sign_g * min_tun_g * float(cur_seg_lens[idx])
                        if idx + 1 <= nv:
                            cur_z[idx + 1] = cur_z[idx] + need_dz
                        elif idx >= 1:
                            cur_z[idx] = cur_z[idx + 1] - need_dz
            return self._project_grade_polytope(cur_stations, cur_z, cur_max_g)

        z_nodes = _apply_osm_clearance_lift(stations, z_nodes, seg_lens, seg_max_g)
        seg_max_g = _cap_structure_grades(stations, z_nodes, seg_lens)
        z_nodes = self._project_grade_polytope(stations, z_nodes, seg_max_g)
        z_nodes = _enforce_tunnel_min_grade(stations, z_nodes, seg_lens, seg_max_g)
        z_nodes, seg_max_g = _enforce_g4_limits(stations, z_nodes, seg_lens, seg_max_g)

        # JTG G6 tunnel portal 66.7 m consistency: first nudge portals clear of H-transition intervals, then shift V-PVIs
        if self.portal_buf_m > 0.0:
            h_intervals = [
                iv
                for hcv in h_align.curves
                for iv in ((hcv.ts_station_m, hcv.sc_station_m), (hcv.cs_station_m, hcv.st_station_m))
            ]

            def _dist_iv(s_pt: float, a: float, b: float) -> float:
                lo_i, hi_i = (a, b) if a <= b else (b, a)
                return max(0.0, lo_i - s_pt, s_pt - hi_i)

            if h_intervals and nv >= 1:
                h_buf = self.portal_buf_m + 15.0
                for _ in range(3):
                    z_at_dense = np.interp(dense_s, stations, z_nodes)
                    in_tun = (z_at_dense - z_ground_dense) < -self.tunnel_cut_threshold_m
                    if not np.any(in_tun):
                        break
                    padded = np.concatenate([[False], in_tun, [False]])
                    edges = np.diff(padded.astype(np.int8))
                    starts = np.where(edges == 1)[0]
                    ends = np.where(edges == -1)[0] - 1
                    portals_h = [
                        float(dense_s[idx_p])
                        for st_i, en_i in zip(starts, ends)
                        if (dense_s[en_i] - dense_s[st_i]) >= 100.0
                        for idx_p in (st_i, en_i)
                    ]
                    if not portals_h:
                        break
                    nudged = False
                    for p in portals_h:
                        near_ivs = [iv for iv in h_intervals if _dist_iv(p, iv[0], iv[1]) < h_buf]
                        if not near_ivs:
                            continue
                        ht_lo = min(min(iv[0], iv[1]) for iv in near_ivs) - h_buf
                        ht_hi = max(max(iv[0], iv[1]) for iv in near_ivs) + h_buf
                        w_ht = (dense_s >= ht_lo) & (dense_s <= ht_hi)
                        if not np.any(w_ht):
                            continue
                        cov_ht = z_ground_dense[w_ht] - z_at_dense[w_ht]
                        lift_need = float(np.max(cov_ht) - (self.tunnel_cut_threshold_m - 1.5))
                        deep_need = float((self.tunnel_cut_threshold_m + 1.5) - np.min(cov_ht))
                        seg_idx = int(np.searchsorted(stations, p, side="right")) - 1
                        seg_idx = max(0, min(n_segs - 1, seg_idx))
                        nodes_to_nudge = [idx for idx in (seg_idx, seg_idx + 1) if 1 <= idx <= nv]
                        if not nodes_to_nudge:
                            nodes_to_nudge = [int(np.argmin(np.abs(stations[1:-1] - p))) + 1]
                        if 0.0 < lift_need <= 45.0 and (lift_need <= deep_need or deep_need <= 0.0):
                            for n_idx in nodes_to_nudge:
                                z_nodes[n_idx] += lift_need + 2.5
                            nudged = True
                        elif 0.0 < deep_need <= 45.0:
                            for n_idx in nodes_to_nudge:
                                z_nodes[n_idx] -= (deep_need + 2.5)
                            nudged = True
                    if not nudged:
                        break
                    seg_max_g = np.minimum(seg_max_g, _cap_structure_grades(stations, z_nodes, seg_lens))
                    z_nodes = _apply_osm_clearance_lift(stations, z_nodes, seg_lens, seg_max_g)
                    z_nodes = self._project_grade_polytope(stations, z_nodes, seg_max_g)

            min_gap_pvi = max(self.lg_min + 20.0, 220.0)
            for _ in range(2):
                z_at_dense = np.interp(dense_s, stations, z_nodes)
                in_tun = (z_at_dense - z_ground_dense) < -self.tunnel_cut_threshold_m
                portals: list[float] = []
                if np.any(in_tun):
                    padded = np.concatenate([[False], in_tun, [False]])
                    edges = np.diff(padded.astype(np.int8))
                    starts = np.where(edges == 1)[0]
                    ends = np.where(edges == -1)[0] - 1
                    for st_i, en_i in zip(starts, ends):
                        if (dense_s[en_i] - dense_s[st_i]) >= 100.0:
                            portals.append(float(dense_s[st_i]))
                            portals.append(float(dense_s[en_i]))
                if not portals:
                    break
                shifted = False
                for m in range(nv):
                    g_in_m = (z_nodes[m + 1] - z_nodes[m]) / max(float(seg_lens[m]), 1e-6) * 100.0
                    g_out_m = (z_nodes[m + 2] - z_nodes[m + 1]) / max(float(seg_lens[m + 1]), 1e-6) * 100.0
                    a_m = abs(g_out_m - g_in_m)
                    k_min_m = self.k_crest_min if g_out_m < g_in_m else self.k_sag_min
                    est_lv_m = (max(k_min_m, float(k_vals[m])) * a_m) if a_m >= self.min_a_lv else 0.0
                    safe_buf_m = self.portal_buf_m + max(25.0, 0.55 * max(self.lv_min, est_lv_m))

                    s_cur = float(stations[m + 1])
                    near = [p for p in portals if abs(s_cur - p) < safe_buf_m]
                    if not near:
                        continue
                    lo_bound = float(stations[m]) + min_gap_pvi
                    hi_bound = float(stations[m + 2]) - min_gap_pvi
                    if lo_bound >= hi_bound:
                        continue
                    cands: list[float] = []
                    for p in near:
                        for sign in (-1.0, 1.0):
                            c = p + sign * safe_buf_m
                            if lo_bound <= c <= hi_bound and all(abs(c - p2) >= safe_buf_m - 1.0 for p2 in portals):
                                cands.append(c)
                    if not cands:
                        continue
                    best_c = min(cands, key=lambda c: abs(c - s_cur))
                    z_nodes[m + 1] = float(
                        np.interp(
                            best_c,
                            [stations[m], s_cur, stations[m + 2]],
                            [z_nodes[m], z_nodes[m + 1], z_nodes[m + 2]],
                        )
                    )
                    stations[m + 1] = best_c
                    shifted = True
                if not shifted:
                    break
                seg_lens = np.diff(stations)
                seg_max_g = np.minimum(seg_max_g, _cap_structure_grades(stations, z_nodes, seg_lens))
                z_nodes = _apply_osm_clearance_lift(stations, z_nodes, seg_lens, seg_max_g)
                z_nodes = self._project_grade_polytope(stations, z_nodes, seg_max_g)

            z_nodes = _enforce_tunnel_min_grade(stations, z_nodes, seg_lens, seg_max_g)
            z_nodes, seg_max_g = _enforce_g4_limits(stations, z_nodes, seg_lens, seg_max_g)

        pvi_s = stations[1:-1]

        # Set minimum K per curve type (crest vs sag) and Lv_min
        k_req = np.empty(nv, dtype=np.float64)
        for m in range(nv):
            g_in = (z_nodes[m + 1] - z_nodes[m]) / seg_lens[m] * 100.0
            g_out = (z_nodes[m + 2] - z_nodes[m + 1]) / seg_lens[m + 1] * 100.0
            A = abs(g_out - g_in)
            k_type_min = self.k_crest_min if g_out < g_in else self.k_sag_min
            k_lv_min = ((self.lv_min + 1.0) / A) if A >= self.min_a_lv else k_type_min
            k_min_m = max(k_type_min, k_lv_min)
            k_req[m] = max(k_min_m, float(k_vals[m]))

        # Prevent vertical curve overlaps & boundary overrun by trimming excess K above minimum
        for m in range(nv):
            g_in = (z_nodes[m + 1] - z_nodes[m]) / seg_lens[m] * 100.0
            g_out = (z_nodes[m + 2] - z_nodes[m + 1]) / seg_lens[m + 1] * 100.0
            A = abs(g_out - g_in)
            if A <= 1e-6:
                continue
            max_half = 0.48 * min(float(seg_lens[m]), float(seg_lens[m + 1]))
            max_k_fit = (2.0 * max_half) / A
            k_req[m] = min(k_req[m], max_k_fit)
            k_type_min = self.k_crest_min if g_out < g_in else self.k_sag_min
            k_lv_min = ((self.lv_min + 1.0) / A) if A >= self.min_a_lv else k_type_min
            k_req[m] = max(k_req[m], min(max_k_fit, max(k_type_min, k_lv_min)))

        # Trim excess K so V-curve [bvc, evc] stays clear of tunnel portal consistency buffer
        if self.portal_buf_m > 0.0:
            z_at_dense_k = np.interp(dense_s, stations, z_nodes)
            in_tun_k = (z_at_dense_k - z_ground_dense) < -self.tunnel_cut_threshold_m
            portals_k: list[float] = []
            if np.any(in_tun_k):
                padded_k = np.concatenate([[False], in_tun_k, [False]])
                edges_k = np.diff(padded_k.astype(np.int8))
                starts_k = np.where(edges_k == 1)[0]
                ends_k = np.where(edges_k == -1)[0] - 1
                for st_i, en_i in zip(starts_k, ends_k):
                    if (dense_s[en_i] - dense_s[st_i]) >= 100.0:
                        portals_k.append(float(dense_s[st_i]))
                        portals_k.append(float(dense_s[en_i]))
            if portals_k:
                for m in range(nv):
                    g_in = (z_nodes[m + 1] - z_nodes[m]) / seg_lens[m] * 100.0
                    g_out = (z_nodes[m + 2] - z_nodes[m + 1]) / seg_lens[m + 1] * 100.0
                    A = abs(g_out - g_in)
                    if A < 0.10:
                        continue
                    min_portal_dist = min(abs(float(pvi_s[m]) - p) for p in portals_k)
                    avail_half = min_portal_dist - self.portal_buf_m - 2.0
                    if avail_half > 0.0:
                        k_type_min = self.k_crest_min if g_out < g_in else self.k_sag_min
                        k_lv_min = ((self.lv_min + 1.0) / A) if A >= self.min_a_lv else k_type_min
                        k_floor = min(float(k_req[m]), max(k_type_min, k_lv_min))
                        k_cap = (2.0 * avail_half) / A
                        k_req[m] = max(k_floor, min(float(k_req[m]), k_cap))

        pvis = [
            VerticalPVI(station_m=float(pvi_s[m]), elev_m=float(z_nodes[m + 1]), k_value_m_per_pct=float(k_req[m]))
            for m in range(nv)
        ]
        return VerticalAlignment(self.origin_elev_m, self.dest_elev_m, L_total, pvis)

    def decode(self, x: np.ndarray, apply_repair: bool = True) -> Alignment3D:
        """Decode normalized vector `x in [0, 1]^D` into a 3D highway alignment."""
        x_clipped = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
        h_align = self._build_horizontal(x_clipped, apply_repair=apply_repair)
        v_align = self._build_vertical(x_clipped, h_align, apply_repair=apply_repair)
        return Alignment3D(h_align, v_align)
