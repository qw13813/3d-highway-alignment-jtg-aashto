"""Stage 1: Terrain- and OSM-aware multi-weight 2D macro-corridor seeding (Dijkstra + PI extraction)."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np

from src.terrain import CorridorTerrain, OSMConstraints


@dataclass(frozen=True)
class CorridorSeed:
    """Extracted macro-corridor horizontal PI chain from Stage 1 graph search."""

    name: str
    pi_xy_list: list[tuple[float, float]]
    path_length_m: float
    raw_xy_path: np.ndarray


def _point_line_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.hypot(ab[0], ab[1]))
    if denom <= 1e-9:
        return float(np.hypot(pt[0] - a[0], pt[1] - a[1]))
    return abs(float(ab[0] * (a[1] - pt[1]) - (a[0] - pt[0]) * ab[1])) / denom


def _douglas_peucker_indices(pts: np.ndarray, eps: float) -> list[int]:
    """Return sorted vertex indices retained by recursive Douglas-Peucker simplification."""
    n = len(pts)
    if n <= 2:
        return list(range(n))

    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a, b = pts[i0], pts[i1]
        best_idx = -1
        best_dist = -1.0
        for k in range(i0 + 1, i1):
            d = _point_line_distance(pts[k], a, b)
            if d > best_dist:
                best_dist = d
                best_idx = k
        if best_dist > eps and best_idx >= 0:
            keep[best_idx] = True
            stack.append((i0, best_idx))
            stack.append((best_idx, i1))
    return [i for i, flag in enumerate(keep) if flag]


def _extract_fixed_interior_pis(
    pts: np.ndarray,
    n_interior_pis: int,
    origin_xy: tuple[float, float],
    dest_xy: tuple[float, float],
    max_lateral_m: float,
) -> list[tuple[float, float]]:
    """Simplify raster path into `n_interior_pis` strictly chord-ordered PIs re-interpolated on `(u, n)`."""
    o = np.asarray(origin_xy, dtype=np.float64)
    d = np.asarray(dest_xy, dtype=np.float64)
    chord = d - o
    L_od = float(np.hypot(chord[0], chord[1]))
    u_hat = chord / max(L_od, 1e-9)
    n_hat = np.array([-u_hat[1], u_hat[0]], dtype=np.float64)

    rel_all = pts - o
    u_all = (rel_all @ u_hat) / max(L_od, 1e-9)
    n_all = rel_all @ n_hat

    # Build a forward-monotonic (u, n) envelope along path order so u shifts never shear n onto ridges
    u_mono_list: list[float] = [0.0]
    n_mono_list: list[float] = [0.0]
    u_cur = 0.0
    for uk, nk in zip(u_all, n_all):
        uf = float(uk)
        if uf > u_cur + 1e-6 and uf < 1.0 - 1e-6:
            u_mono_list.append(uf)
            n_mono_list.append(float(nk))
            u_cur = uf
    u_mono_list.append(1.0)
    n_mono_list.append(0.0)
    u_mono = np.asarray(u_mono_list, dtype=np.float64)
    n_mono = np.asarray(n_mono_list, dtype=np.float64)

    chosen_u: np.ndarray | None = None
    for eps in (350.0, 220.0, 140.0, 80.0, 40.0):
        idxs = _douglas_peucker_indices(pts, eps)
        interior_u = [float(u_all[idx]) for idx in idxs[1:-1] if 0.05 <= float(u_all[idx]) <= 0.95]
        if len(interior_u) >= n_interior_pis:
            pick = np.linspace(0, len(interior_u) - 1, n_interior_pis, dtype=int)
            chosen_u = np.asarray([interior_u[j] for j in pick], dtype=np.float64)
            break

    if chosen_u is None:
        u_vals = np.linspace(0.08, 0.92, n_interior_pis, dtype=np.float64)
    else:
        u_vals = np.clip(np.sort(chosen_u), 0.06, 0.94)

    min_gap = min(0.06, 0.70 / max(1, n_interior_pis))
    for i in range(1, n_interior_pis):
        if u_vals[i] < u_vals[i - 1] + min_gap:
            u_vals[i] = u_vals[i - 1] + min_gap
    if u_vals[-1] > 0.94:
        shift = u_vals[-1] - 0.94
        u_vals = np.clip(u_vals - shift, 0.06, 0.94)
        for i in range(n_interior_pis - 2, -1, -1):
            if u_vals[i] > u_vals[i + 1] - min_gap:
                u_vals[i] = max(0.06, u_vals[i + 1] - min_gap)

    # Re-interpolate lateral offsets strictly at the final adjusted u positions
    n_vals = np.clip(np.interp(u_vals, u_mono, n_mono), -0.94 * max_lateral_m, 0.94 * max_lateral_m)

    pis: list[tuple[float, float]] = []
    for u, lat in zip(u_vals, n_vals):
        xy = o + (u * L_od) * u_hat + lat * n_hat
        pis.append((float(xy[0]), float(xy[1])))
    return pis


def generate_corridor_seeds(
    origin_xy: tuple[float, float],
    dest_xy: tuple[float, float],
    terrain: CorridorTerrain,
    osm: OSMConstraints | None,
    n_h_pis: int = 7,
    max_lateral_m: float = 5000.0,
    stride: int = 3,
    origin_elev_m: float | None = None,
    dest_elev_m: float | None = None,
) -> list[CorridorSeed]:
    """Run 8 diverse elevation- and OSM-aware Dijkstra corridor searches on coarsened DEM+OSM."""
    elev_c = terrain.elev[::stride, ::stride]
    slope_c = terrain.slope_deg[::stride, ::stride]
    xs_c = terrain.xs[::stride]
    ys_c = terrain.ys[::stride]
    h, w = elev_c.shape

    if osm is not None:
        H_full, W_full = terrain.elev.shape
        xx_full, yy_full = np.meshgrid(terrain.xs, terrain.ys)
        w_f, b_f, s_f, cc_f = osm.sample_masks(xx_full.ravel(), yy_full.ravel())
        w_f = w_f.reshape(H_full, W_full)
        b_f = b_f.reshape(H_full, W_full)
        s_f = s_f.reshape(H_full, W_full)
        cc_f = cc_f.reshape(H_full, W_full)
        pad_h = h * stride - H_full
        pad_w = w * stride - W_full
        if pad_h > 0 or pad_w > 0:
            w_f = np.pad(w_f, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            b_f = np.pad(b_f, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
            s_f = np.pad(s_f, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
            cc_f = np.pad(cc_f, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        water_c = w_f.reshape(h, stride, w, stride).max(axis=(1, 3))
        built_c = b_f.reshape(h, stride, w, stride).max(axis=(1, 3)).astype(np.float64)
        sens_c = s_f.reshape(h, stride, w, stride).max(axis=(1, 3)).astype(np.float64)
        rail_c = (cc_f == 2).reshape(h, stride, w, stride).max(axis=(1, 3)).astype(np.float64)
    else:
        water_c = np.zeros((h, w), dtype=np.uint8)
        built_c = np.zeros((h, w), dtype=np.float64)
        sens_c = np.zeros((h, w), dtype=np.float64)
        rail_c = np.zeros((h, w), dtype=np.float64)

    xx, yy = np.meshgrid(xs_c, ys_c)
    river_c = (water_c == 2).astype(np.float64)

    r_o = int(np.clip(np.argmin(np.abs(ys_c - origin_xy[1])), 2, h - 3))
    c_o = int(np.clip(np.argmin(np.abs(xs_c - origin_xy[0])), 2, w - 3))
    r_d = int(np.clip(np.argmin(np.abs(ys_c - dest_xy[1])), 2, h - 3))
    c_d = int(np.clip(np.argmin(np.abs(xs_c - dest_xy[0])), 2, w - 3))

    o_vec = np.asarray(origin_xy, dtype=np.float64)
    d_vec = np.asarray(dest_xy, dtype=np.float64)
    chord = d_vec - o_vec
    L_od = max(float(np.hypot(chord[0], chord[1])), 1.0)
    u_hat = chord / L_od
    n_hat = np.array([-u_hat[1], u_hat[0]], dtype=np.float64)

    z_o = float(origin_elev_m) if origin_elev_m is not None else float(terrain.sample_elevation(o_vec[0], o_vec[1]))
    z_d = float(dest_elev_m) if dest_elev_m is not None else float(terrain.sample_elevation(d_vec[0], d_vec[1]))

    u_frac_grid = np.clip(((xx - o_vec[0]) * u_hat[0] + (yy - o_vec[1]) * u_hat[1]) / L_od, 0.0, 1.0)
    u_dist = u_frac_grid * L_od
    z_chord_grid = z_o + u_frac_grid * (z_d - z_o)
    elev_chord_dev = np.square((elev_c - z_chord_grid) / 100.0)
    elev_contour_abs = np.abs(elev_c - z_chord_grid) / 100.0
    z_hi_env = np.minimum(z_o + 0.055 * u_dist, z_d + 0.055 * (L_od - u_dist))
    z_lo_env = np.maximum(z_o - 0.055 * u_dist, z_d - 0.055 * (L_od - u_dist))
    out_env = np.maximum(0.0, elev_c - z_hi_env) + np.maximum(0.0, z_lo_env - elev_c)
    elev_valley_env = np.square(out_env / 80.0) + 0.35 * np.square(np.maximum(0.0, elev_c - z_lo_env) / 150.0)

    lat_offset_grid = (xx - o_vec[0]) * n_hat[0] + (yy - o_vec[1]) * n_hat[1]
    in_corridor = np.abs(lat_offset_grid) <= max_lateral_m + 300.0

    dx_c = float(abs(xs_c[1] - xs_c[0]))
    dy_c = float(abs(ys_c[1] - ys_c[0]))
    neighbors = [
        (-1, 0, dy_c),
        (1, 0, dy_c),
        (0, -1, dx_c),
        (0, 1, dx_c),
        (-1, -1, math.hypot(dx_c, dy_c)),
        (-1, 1, math.hypot(dx_c, dy_c)),
        (1, -1, math.hypot(dx_c, dy_c)),
        (1, 1, math.hypot(dx_c, dy_c)),
    ]

    # 8 genuinely diverse routing profiles including hillside grade-contour tracking:
    # (name, elev_mode, w_elev, w_slope, w_grade, w_built, w_sens, w_river, w_rail, lat_bias)
    profiles = [
        ("valley_floor_low", "low", 8.0, 1.20, 2.00, 4.0, 0.5, 6.5, 2.5, 0.0),
        ("grade_contour_mild", "contour", 4.0, 0.50, 0.25, 2.5, 0.4, 1.2, 1.5, 0.0),
        ("valley_gentle", "low", 4.0, 2.80, 4.00, 6.0, 1.5, 6.0, 3.0, 0.0),
        ("grade_contour_strict", "contour", 8.0, 0.35, 0.15, 2.0, 0.4, 0.8, 1.5, 0.0),
        ("built_avoid", "chord", 3.0, 1.00, 1.50, 22.0, 6.0, 4.0, 6.0, 0.0),
        ("direct_chord_tunnel", "chord", 0.0, 0.05, 0.05, 3.0, 0.5, 1.5, 2.0, 0.0),
        ("left_develop", "chord", 1.5, 1.00, 1.50, 5.0, 1.0, 2.5, 2.5, -3.5),
        ("right_develop", "chord", 1.5, 1.00, 1.50, 5.0, 1.0, 2.5, 2.5, +3.5),
    ]

    seeds: list[CorridorSeed] = []
    start_node = r_o * w + c_o
    goal_node = r_d * w + c_d

    for name, elev_mode, w_elev, w_slope, w_grade, w_built, w_sens, w_river, w_rail, lat_bias in profiles:
        if elev_mode == "low":
            elev_term = elev_valley_env
        elif elev_mode == "contour":
            elev_term = elev_contour_abs
        else:
            elev_term = elev_chord_dev
        node_pen = (
            1.0
            + w_elev * elev_term
            + w_slope * np.square(slope_c / 30.0)
            + w_built * built_c
            + w_sens * sens_c
            + w_river * river_c
            + w_rail * rail_c
        )
        if lat_bias != 0.0:
            node_pen = node_pen + np.maximum(0.0, lat_bias * (lat_offset_grid / max_lateral_m) + abs(lat_bias) * 0.25)
        node_pen = np.where(in_corridor, node_pen, 1e6)

        dist = np.full(h * w, np.inf, dtype=np.float64)
        parent = np.full(h * w, -1, dtype=np.int32)
        dist[start_node] = 0.0
        pq: list[tuple[float, int]] = [(0.0, start_node)]

        while pq:
            d_cur, u = heapq.heappop(pq)
            if d_cur > dist[u]:
                continue
            if u == goal_node:
                break
            ur = u // w
            uc = u % w
            z_u = float(elev_c[ur, uc])
            for dr, dc, step_len in neighbors:
                vr = ur + dr
                vc = uc + dc
                if vr < 1 or vr >= h - 1 or vc < 1 or vc >= w - 1:
                    continue
                v = vr * w + vc
                dz = abs(float(elev_c[vr, vc]) - z_u)
                grade = dz / step_len
                edge_cost = step_len * (
                    float(node_pen[vr, vc]) + w_grade * ((grade / 0.06) ** 2)
                )
                nd = d_cur + edge_cost
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        path_nodes: list[int] = []
        cur = goal_node
        while cur != -1:
            path_nodes.append(cur)
            if cur == start_node:
                break
            cur = int(parent[cur])
        path_nodes.reverse()

        if len(path_nodes) < 3:
            raw_pts = np.linspace(o_vec, d_vec, 20)
        else:
            raw_pts = np.array(
                [[float(xs_c[idx % w]), float(ys_c[idx // w])] for idx in path_nodes],
                dtype=np.float64,
            )
            raw_pts[0] = o_vec
            raw_pts[-1] = d_vec

        diffs = np.diff(raw_pts, axis=0)
        path_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        pi_list = _extract_fixed_interior_pis(raw_pts, n_h_pis, origin_xy, dest_xy, max_lateral_m)
        seeds.append(
            CorridorSeed(
                name=name,
                pi_xy_list=pi_list,
                path_length_m=path_len,
                raw_xy_path=raw_pts,
            )
        )

    return seeds
