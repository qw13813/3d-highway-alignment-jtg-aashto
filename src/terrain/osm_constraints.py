"""OpenStreetMap (OSM) control-layer fetcher, UTM rasterizer, and query interface.

Implements Golden Engineering Balance (Option 1):
- Band 1 (water): rivers, streams, canals, waterbodies (triggers river bridge crossings)
- Band 2 (built): buildings, residential landuse, towns/villages (high ROW / demolition penalty)
- Band 3 (sensitive): protected areas, schools, hospitals, universities
- Band 4 (crossing): 1 = major road (motorway/trunk/primary/secondary), 2 = railway (grade-separation)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import transform as shapely_transform

OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)


def _overpass_query_bbox(south: float, west: float, north: float, east: float) -> str:
    """Build a single compact Overpass QL query covering Tier 1 + Tier 2 elements."""
    bb = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    return f"""
[out:json][timeout:60];
(
  way["waterway"~"^(river|stream|canal)$"]({bb});
  way["natural"="water"]({bb});
  relation["natural"="water"]({bb});
  way["building"]({bb});
  way["landuse"="residential"]({bb});
  node["place"~"^(town|village|hamlet)$"]({bb});
  way["boundary"="protected_area"]({bb});
  relation["boundary"="protected_area"]({bb});
  way["amenity"~"^(school|hospital|university)$"]({bb});
  node["amenity"~"^(school|hospital)$"]({bb});
  way["highway"~"^(motorway|trunk|primary|secondary)$"]({bb});
  way["railway"~"^(rail|light_rail|narrow_gauge)$"]({bb});
);
out body;
>;
out skel qt;
""".strip()


def _fetch_overpass_json(query: str, timeout_s: float = 65.0) -> dict[str, Any]:
    """Query Overpass API with mirror fallback and polite retries."""
    import requests

    last_err: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        for attempt in range(1, 3):
            try:
                resp = requests.post(
                    endpoint,
                    data={"data": query},
                    timeout=timeout_s,
                    headers={"User-Agent": "SCI-Highway-Alignment-Research/1.0"},
                )
                resp.raise_for_status()
                payload = resp.json()
                if "elements" in payload:
                    return payload
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def _way_coords(way_el: dict[str, Any], node_map: dict[int, tuple[float, float]]) -> list[tuple[float, float]]:
    coords: list[tuple[float, float]] = []
    for nid in way_el.get("nodes", []):
        pt = node_map.get(int(nid))
        if pt is not None:
            coords.append(pt)
    return coords


def _to_polygon_or_line(coords: list[tuple[float, float]], force_polygon: bool = False):
    if len(coords) < 2:
        return None
    if (force_polygon or coords[0] == coords[-1]) and len(coords) >= 4:
        ring = coords if coords[0] == coords[-1] else coords + [coords[0]]
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly if not poly.is_empty else None
    return LineString(coords)


def fetch_and_rasterize_osm_constraints(
    corridor: dict[str, Any],
    dem_tif_path: Path,
    out_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    """Fetch OSM Tier 1+2 elements over `dem_tif_path` extent and rasterize to 4-band uint8 GeoTIFF."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tif = out_dir / f"{corridor['id']}_constraints_utm.tif"
    out_summary = out_dir / f"{corridor['id']}_osm_summary.json"

    with rasterio.open(dem_tif_path) as dem:
        height, width = dem.height, dem.width
        transform = dem.transform
        crs = dem.crs
        west, south, east, north = transform_bounds(crs, "EPSG:4326", *dem.bounds, densify_pts=16)

    query = _overpass_query_bbox(south, west, north, east)
    payload = _fetch_overpass_json(query)
    elements = payload.get("elements", [])

    node_map: dict[int, tuple[float, float]] = {}
    way_map: dict[int, dict[str, Any]] = {}
    for el in elements:
        etype = el.get("type")
        if etype == "node" and "lat" in el and "lon" in el:
            node_map[int(el["id"])] = (float(el["lon"]), float(el["lat"]))
        elif etype == "way":
            way_map[int(el["id"])] = el

    to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform

    stream_geoms: list[Any] = []
    river_geoms: list[Any] = []
    built_geoms: list[Any] = []
    sensitive_geoms: list[Any] = []
    major_road_geoms: list[Any] = []
    railway_geoms: list[Any] = []

    counts = {
        "water_features": 0,
        "stream_features": 0,
        "river_features": 0,
        "built_features": 0,
        "sensitive_features": 0,
        "major_road_features": 0,
        "railway_features": 0,
    }

    for el in elements:
        etype = el.get("type")
        tags = el.get("tags") or {}
        if not tags:
            continue

        if etype == "node" and "lat" in el and "lon" in el:
            pt_utm = shapely_transform(to_utm, Point(float(el["lon"]), float(el["lat"])))
            if tags.get("place") in {"town", "village", "hamlet"}:
                built_geoms.append(pt_utm.buffer(150.0))
                counts["built_features"] += 1
            if tags.get("amenity") in {"school", "hospital"}:
                sensitive_geoms.append(pt_utm.buffer(60.0))
                counts["sensitive_features"] += 1
            continue

        if etype == "way":
            coords = _way_coords(el, node_map)
            if len(coords) < 2:
                continue

            ww = tags.get("waterway")
            if ww in {"river", "stream", "canal"} or tags.get("natural") == "water":
                is_major = ww in {"river", "canal"} or tags.get("natural") == "water"
                g = _to_polygon_or_line(coords, force_polygon=(tags.get("natural") == "water"))
                if g is not None:
                    g_utm = shapely_transform(to_utm, g)
                    if g_utm.geom_type == "LineString":
                        buf = 20.0 if is_major else 10.0
                        g_utm = g_utm.buffer(buf)
                    if is_major:
                        river_geoms.append(g_utm)
                        counts["river_features"] += 1
                    else:
                        stream_geoms.append(g_utm)
                        counts["stream_features"] += 1
                    counts["water_features"] += 1

            if "building" in tags or tags.get("landuse") == "residential":
                is_poly = "building" in tags or tags.get("landuse") == "residential"
                g = _to_polygon_or_line(coords, force_polygon=is_poly)
                if g is not None:
                    g_utm = shapely_transform(to_utm, g)
                    if "building" in tags:
                        g_utm = g_utm.buffer(10.0)
                    built_geoms.append(g_utm)
                    counts["built_features"] += 1

            if tags.get("boundary") == "protected_area" or tags.get("amenity") in {"school", "hospital", "university"}:
                g = _to_polygon_or_line(coords, force_polygon=True)
                if g is not None:
                    g_utm = shapely_transform(to_utm, g)
                    sensitive_geoms.append(g_utm)
                    counts["sensitive_features"] += 1

            if tags.get("highway") in {"motorway", "trunk", "primary", "secondary"}:
                g_utm = shapely_transform(to_utm, LineString(coords)).buffer(15.0)
                major_road_geoms.append(g_utm)
                counts["major_road_features"] += 1

            if tags.get("railway") in {"rail", "light_rail", "narrow_gauge"}:
                g_utm = shapely_transform(to_utm, LineString(coords)).buffer(20.0)
                railway_geoms.append(g_utm)
                counts["railway_features"] += 1

        elif etype == "relation":
            outer_polys: list[Polygon] = []
            for mem in el.get("members", []):
                if mem.get("type") == "way" and mem.get("role", "outer") in {"outer", ""}:
                    w_el = way_map.get(int(mem["ref"]))
                    if w_el is not None:
                        coords = _way_coords(w_el, node_map)
                        p = _to_polygon_or_line(coords, force_polygon=True)
                        if isinstance(p, Polygon):
                            outer_polys.append(p)
            if not outer_polys:
                continue
            geom_utm = shapely_transform(to_utm, MultiPolygon(outer_polys) if len(outer_polys) > 1 else outer_polys[0])
            if tags.get("natural") == "water":
                river_geoms.append(geom_utm)
                counts["river_features"] += 1
                counts["water_features"] += 1
            if tags.get("boundary") == "protected_area":
                sensitive_geoms.append(geom_utm)
                counts["sensitive_features"] += 1

    def _rast(geoms: list[Any], burn_val: int = 1, base: np.ndarray | None = None) -> np.ndarray:
        out = base if base is not None else np.zeros((height, width), dtype=np.uint8)
        if not geoms:
            return out
        shapes = [(g, burn_val) for g in geoms if g is not None and not g.is_empty]
        if not shapes:
            return out
        return rasterize(
            shapes,
            out=out,
            transform=transform,
            all_touched=True,
            dtype="uint8",
        )

    band_water = _rast(stream_geoms, 1)
    band_water = _rast(river_geoms, 2, base=band_water)
    band_built = _rast(built_geoms, 1)
    band_sensitive = _rast(sensitive_geoms, 1)
    band_crossing = _rast(major_road_geoms, 1)
    band_crossing = _rast(railway_geoms, 2, base=band_crossing)

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 4,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "nodata": None,
        "compress": "deflate",
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(band_water, 1)
        dst.write(band_built, 2)
        dst.write(band_sensitive, 3)
        dst.write(band_crossing, 4)
        dst.set_band_description(1, "water_code_1stream_2river")
        dst.set_band_description(2, "built_mask")
        dst.set_band_description(3, "sensitive_mask")
        dst.set_band_description(4, "crossing_code_1road_2rail")

    total_px = float(height * width)
    summary = {
        "corridor_id": corridor["id"],
        "wgs84_bbox": [round(west, 5), round(south, 5), round(east, 5), round(north, 5)],
        "grid_shape": [height, width],
        "feature_counts": counts,
        "coverage_pct": {
            "water_pct": round(float((band_water > 0).sum()) / total_px * 100.0, 2),
            "stream_pct": round(float((band_water == 1).sum()) / total_px * 100.0, 2),
            "river_pct": round(float((band_water == 2).sum()) / total_px * 100.0, 2),
            "built_pct": round(float((band_built > 0).sum()) / total_px * 100.0, 2),
            "sensitive_pct": round(float((band_sensitive > 0).sum()) / total_px * 100.0, 2),
            "major_road_pct": round(float((band_crossing == 1).sum()) / total_px * 100.0, 2),
            "railway_pct": round(float((band_crossing == 2).sum()) / total_px * 100.0, 2),
        },
    }
    with out_summary.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    return out_tif, summary


class OSMConstraints:
    """In-memory OSM control masks aligned pixel-for-pixel with `CorridorTerrain`."""

    def __init__(self, tif_path: Path) -> None:
        self.tif_path = Path(tif_path)
        with rasterio.open(self.tif_path) as src:
            self.crs = src.crs
            self.transform = src.transform
            self.shape = (src.height, src.width)
            self.water = src.read(1)
            self.built = src.read(2)
            self.sensitive = src.read(3)
            self.crossing = src.read(4)

    def sample_masks(
        self,
        x: np.ndarray | float,
        y: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Nearest-cell lookup of `(water_code, is_built, is_sensitive, crossing_code)` at UTM `(x, y)`."""
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        rows, cols = rasterio.transform.rowcol(self.transform, x_arr, y_arr)
        rows_arr = np.asarray(rows, dtype=np.int64)
        cols_arr = np.asarray(cols, dtype=np.int64)

        h, w = self.shape
        in_bounds = (rows_arr >= 0) & (rows_arr < h) & (cols_arr >= 0) & (cols_arr < w)
        safe_r = np.clip(rows_arr, 0, h - 1)
        safe_c = np.clip(cols_arr, 0, w - 1)

        water_code = np.where(in_bounds, self.water[safe_r, safe_c], np.uint8(0))
        is_built = np.where(in_bounds, self.built[safe_r, safe_c] > 0, False)
        is_sensitive = np.where(in_bounds, self.sensitive[safe_r, safe_c] > 0, False)
        crossing_code = np.where(in_bounds, self.crossing[safe_r, safe_c], np.uint8(0))
        return water_code, is_built, is_sensitive, crossing_code
