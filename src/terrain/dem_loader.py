"""Copernicus GLO-30 DEM loader, UTM reprojector, and topographic diagnostics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds as window_from_bounds
from scipy.interpolate import RegularGridInterpolator


def copernicus_tile_name(lat: float, lon: float) -> str:
    """Return the Copernicus DEM GLO-30 1-degree tile directory name containing `(lat, lon)`."""
    lat_deg = math.floor(lat)
    lon_deg = math.floor(lon)
    ns = f"N{lat_deg:02d}_00" if lat_deg >= 0 else f"S{abs(lat_deg):02d}_00"
    ew = f"E{lon_deg:03d}_00" if lon_deg >= 0 else f"W{abs(lon_deg):03d}_00"
    return f"Copernicus_DSM_COG_10_{ns}_{ew}_DEM"


def copernicus_tile_url(lat: float, lon: float) -> str:
    """Return the public AWS Open Data HTTPS URL for a Copernicus GLO-30 COG tile."""
    name = copernicus_tile_name(lat, lon)
    return f"https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/{name}/{name}.tif"


def _resolve_planetary_computer_url(tile_name: str) -> str:
    """Resolve a free signed SAS download URL from Microsoft Planetary Computer STAC."""
    import requests

    item_url = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/cop-dem-glo-30/items/{tile_name}"
    item = requests.get(item_url, timeout=30).json()
    raw_href = item["assets"]["data"]["href"]
    signed = requests.get(
        "https://planetarycomputer.microsoft.com/api/sas/v1/sign",
        params={"href": raw_href},
        timeout=30,
    ).json()
    return str(signed["href"])


class _HTTPRangeFile:
    """Seekable read-only file wrapper backed by HTTP Range requests (for remote COGs)."""

    def __init__(self, url: str, timeout_s: float = 30.0) -> None:
        import requests

        self._url = url
        self._timeout = timeout_s
        self._session = requests.Session()
        head = self._session.head(url, timeout=timeout_s)
        head.raise_for_status()
        self._size = int(head.headers["Content-Length"])
        self._pos = 0
        # Prefetch first 256 KB (TIFF IFD + tile offset/bytecount tables) in a single request
        pref_end = min(self._size - 1, 262143)
        r = self._session.get(url, headers={"Range": f"bytes=0-{pref_end}"}, timeout=timeout_s)
        r.raise_for_status()
        self._header_cache = r.content

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = self._size - self._pos
        if size == 0 or self._pos >= self._size:
            return b""
        end = min(self._size - 1, self._pos + size - 1)
        if end < len(self._header_cache):
            chunk = self._header_cache[self._pos : end + 1]
            self._pos += len(chunk)
            return chunk
        resp = self._session.get(
            self._url,
            headers={"Range": f"bytes={self._pos}-{end}"},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.content
        self._pos += len(data)
        return data


def _validate_single_tile_bbox(bbox_lon_lat: list[float]) -> str:
    """Ensure `[min_lon, min_lat, max_lon, max_lat]` sits inside a single 1x1 degree tile."""
    min_lon, min_lat, max_lon, max_lat = bbox_lon_lat
    t_sw = copernicus_tile_name(min_lat, min_lon)
    t_ne = copernicus_tile_name(max_lat - 1e-9, max_lon - 1e-9)
    if t_sw != t_ne:
        raise ValueError(
            f"Bounding box {bbox_lon_lat} crosses Copernicus 1-deg tiles ({t_sw} vs {t_ne})."
        )
    return copernicus_tile_url(min_lat, min_lon)


def _read_cog_window_via_range(
    url: str,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> tuple[np.ndarray, rasterio.Affine, str, float | None]:
    """Read ONLY the COG internal tiles intersecting `(min_lon, min_lat, max_lon, max_lat)`."""
    import tifffile

    http_file = _HTTPRangeFile(url)
    with tifffile.TiffFile(http_file) as tif:
        page = tif.pages[0]
        img_h, img_w = page.shape
        tile_h = page.tilelength
        tile_w = page.tilewidth
        scale = page.tags["ModelPixelScaleTag"].value
        tie = page.tags["ModelTiepointTag"].value
        nodata_tag = page.tags.get("GDAL_NODATA")
        src_nodata = float(nodata_tag.value) if nodata_tag is not None else None

        px_scale_x, px_scale_y = float(scale[0]), float(scale[1])
        origin_lon, origin_lat = float(tie[3]), float(tie[4])
        src_transform = rasterio.Affine(
            px_scale_x, 0.0, origin_lon, 0.0, -px_scale_y, origin_lat
        )

        # Compute pixel window for bounding box
        col_min = max(0, int(math.floor((min_lon - origin_lon) / px_scale_x)))
        col_max = min(img_w - 1, int(math.ceil((max_lon - origin_lon) / px_scale_x)))
        row_min = max(0, int(math.floor((origin_lat - max_lat) / px_scale_y)))
        row_max = min(img_h - 1, int(math.ceil((origin_lat - min_lat) / px_scale_y)))

        tx0, tx1 = col_min // tile_w, col_max // tile_w
        ty0, ty1 = row_min // tile_h, row_max // tile_h
        n_tiles_x = math.ceil(img_w / tile_w)

        mosaic_h = (ty1 - ty0 + 1) * tile_h
        mosaic_w = (tx1 - tx0 + 1) * tile_w
        mosaic = np.empty((mosaic_h, mosaic_w), dtype=page.dtype)

        offsets = page.dataoffsets
        bytecounts = page.databytecounts
        fh = page.parent.filehandle

        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tile_idx = ty * n_tiles_x + tx
                fh.seek(offsets[tile_idx])
                raw_bytes = fh.read(bytecounts[tile_idx])
                decoded, _, _ = page.decode(raw_bytes, tile_idx)
                tile_arr = decoded[0, :, :, 0] if decoded.ndim == 4 else np.squeeze(decoded)
                th, tw = tile_arr.shape
                y_off = (ty - ty0) * tile_h
                x_off = (tx - tx0) * tile_w
                mosaic[y_off : y_off + th, x_off : x_off + tw] = tile_arr

        r0 = row_min - ty0 * tile_h
        r1 = row_max - ty0 * tile_h + 1
        c0 = col_min - tx0 * tile_w
        c1 = col_max - tx0 * tile_w + 1
        cropped = mosaic[r0:r1, c0:c1].astype(np.float32)
        win_transform = src_transform * rasterio.Affine.translation(col_min, row_min)
        return cropped, win_transform, "EPSG:4326", src_nodata


def download_and_reproject_corridor_dem(
    corridor: dict[str, Any],
    out_dir: Path,
    target_res_m: float = 30.0,
    utm_buffer_m: float = 3000.0,
) -> Path:
    """Stream ONLY intersecting COG tiles via HTTP Range and save a zero-NaN UTM float32 GeoTIFF."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{corridor['id']}_utm.tif"

    bbox = corridor["bbox_lon_lat"]
    tile_url = _validate_single_tile_bbox(bbox)
    min_lon, min_lat, max_lon, max_lat = bbox
    tile_name = copernicus_tile_name(min_lat, min_lon)
    dst_crs = corridor["utm_epsg"]

    # Build exact axis-aligned UTM target grid around O-D endpoints (+ buffer)
    to_utm = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    to_wgs = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
    o_lat, o_lon = corridor["origin_lat_lon"]
    d_lat, d_lon = corridor["destination_lat_lon"]
    ox, oy = to_utm.transform(o_lon, o_lat)
    dx_pt, dy_pt = to_utm.transform(d_lon, d_lat)

    utm_min_x = math.floor((min(ox, dx_pt) - utm_buffer_m) / target_res_m) * target_res_m
    utm_max_x = math.ceil((max(ox, dx_pt) + utm_buffer_m) / target_res_m) * target_res_m
    utm_min_y = math.floor((min(oy, dy_pt) - utm_buffer_m) / target_res_m) * target_res_m
    utm_max_y = math.ceil((max(oy, dy_pt) + utm_buffer_m) / target_res_m) * target_res_m

    dst_width = int(round((utm_max_x - utm_min_x) / target_res_m))
    dst_height = int(round((utm_max_y - utm_min_y) / target_res_m))
    dst_transform = rasterio.Affine(target_res_m, 0.0, utm_min_x, 0.0, -target_res_m, utm_max_y)

    # Project all 4 UTM corners back to WGS84 + 0.02 deg pad so source encloses rotated UTM grid
    corners_x = [utm_min_x, utm_max_x, utm_max_x, utm_min_x]
    corners_y = [utm_min_y, utm_min_y, utm_max_y, utm_max_y]
    c_lons, c_lats = to_wgs.transform(corners_x, corners_y)
    tile_lat0 = float(math.floor(min_lat))
    tile_lon0 = float(math.floor(min_lon))
    pad_deg = 0.02
    req_min_lon = max(tile_lon0, min(c_lons) - pad_deg)
    req_max_lon = min(tile_lon0 + 1.0 - 1e-4, max(c_lons) + pad_deg)
    req_min_lat = max(tile_lat0, min(c_lats) - pad_deg)
    req_max_lat = min(tile_lat0 + 1.0 - 1e-4, max(c_lats) + pad_deg)

    try:
        src_url = _resolve_planetary_computer_url(tile_name)
        src_arr, src_transform, src_crs, src_nodata = _read_cog_window_via_range(
            src_url, req_min_lon, req_min_lat, req_max_lon, req_max_lat
        )
    except Exception:
        src_arr, src_transform, src_crs, src_nodata = _read_cog_window_via_range(
            tile_url, req_min_lon, req_min_lat, req_max_lon, req_max_lat
        )

    dst_arr = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )

    nan_count = int(np.isnan(dst_arr).sum())
    if nan_count > 0:
        raise RuntimeError(
            f"Reprojected UTM DEM for {corridor['id']} still contains {nan_count} NaN pixels."
        )

    profile = {
        "driver": "GTiff",
        "height": dst_height,
        "width": dst_width,
        "count": 1,
        "dtype": "float32",
        "crs": dst_crs,
        "transform": dst_transform,
        "nodata": float("nan"),
        "compress": "deflate",
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(dst_arr, 1)

    return out_path


class CorridorTerrain:
    """In-memory UTM terrain surface with bilinear interpolation and ruggedness metrics."""

    def __init__(self, tif_path: Path) -> None:
        self.tif_path = Path(tif_path)
        with rasterio.open(self.tif_path) as src:
            raw_elev = src.read(1).astype(np.float64)
            self.transform = src.transform
            self.bounds = src.bounds
            self.crs = src.crs
            self.dx = abs(float(src.transform.a))
            self.dy = abs(float(src.transform.e))
            height, width = raw_elev.shape
            cols = np.arange(width, dtype=np.int64)
            rows = np.arange(height, dtype=np.int64)
            xs, _ = rasterio.transform.xy(src.transform, np.zeros_like(cols), cols, offset="center")
            _, ys = rasterio.transform.xy(src.transform, rows, np.zeros_like(rows), offset="center")
            xs_arr = np.asarray(xs, dtype=np.float64)
            ys_arr = np.asarray(ys, dtype=np.float64)

        # Ensure strictly ascending ys for RegularGridInterpolator
        if ys_arr[0] > ys_arr[-1]:
            ys_arr = ys_arr[::-1]
            raw_elev = raw_elev[::-1, :]
        if xs_arr[0] > xs_arr[-1]:
            xs_arr = xs_arr[::-1]
            raw_elev = raw_elev[:, ::-1]

        self.xs = xs_arr
        self.ys = ys_arr
        self.elev = raw_elev
        self._interpolator = RegularGridInterpolator(
            (self.ys, self.xs),
            self.elev,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        self._dz_dy_grid, self._dz_dx_grid = np.gradient(self.elev, self.dy, self.dx)
        self._gx_interp = RegularGridInterpolator(
            (self.ys, self.xs),
            self._dz_dx_grid,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        self._gy_interp = RegularGridInterpolator(
            (self.ys, self.xs),
            self._dz_dy_grid,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        self.slope_deg = self._compute_slope_deg()
        self.tri_m = self._compute_riley_tri()

    def _compute_slope_deg(self) -> np.ndarray:
        dz_dy, dz_dx = np.gradient(self.elev, self.dy, self.dx)
        slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
        return np.degrees(slope_rad)

    def _compute_riley_tri(self) -> np.ndarray:
        """Compute Riley et al. (1999) Terrain Ruggedness Index over 3x3 neighborhood."""
        padded = np.pad(self.elev, pad_width=1, mode="edge")
        center = self.elev
        sq_diffs = np.zeros_like(self.elev, dtype=np.float64)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                neighbor = padded[1 + dr : 1 + dr + center.shape[0], 1 + dc : 1 + dc + center.shape[1]]
                sq_diffs += (neighbor - center) ** 2
        return np.sqrt(sq_diffs)

    def sample_elevation(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
        """Bilinear elevation lookup at UTM `(x, y)` coordinates."""
        scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        pts = np.column_stack([y_arr, x_arr])
        vals = self._interpolator(pts)
        return float(vals[0]) if scalar else vals

    def sample_gradient(self, x: np.ndarray | float, y: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Bilinear terrain gradient `(dz/dx, dz/dy)` lookup using cached interpolators."""
        x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y_arr = np.atleast_1d(np.asarray(y, dtype=np.float64))
        pts = np.column_stack([y_arr, x_arr])
        return self._gx_interp(pts), self._gy_interp(pts)

    def latlon_to_utm(self, lat: float, lon: float) -> tuple[float, float]:
        """Project WGS84 `(lat, lon)` to this terrain's UTM `(x, y)` meters."""
        transformer = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        x_m, y_m = transformer.transform(lon, lat)
        return float(x_m), float(y_m)

    def compute_corridor_stats(
        self,
        origin_lat_lon: list[float],
        dest_lat_lon: list[float],
    ) -> dict[str, Any]:
        """Measure O-D straight distance, elevation relief, slope, and TRI statistics."""
        ox, oy = self.latlon_to_utm(origin_lat_lon[0], origin_lat_lon[1])
        dx_pt, dy_pt = self.latlon_to_utm(dest_lat_lon[0], dest_lat_lon[1])
        od_dist_m = math.hypot(dx_pt - ox, dy_pt - oy)
        o_elev = float(self.sample_elevation(ox, oy))
        d_elev = float(self.sample_elevation(dx_pt, dy_pt))
        od_diff = d_elev - o_elev
        od_chord_grade = (abs(od_diff) / od_dist_m * 100.0) if od_dist_m > 0 else 0.0

        valid_elev = self.elev[~np.isnan(self.elev)]
        valid_slope = self.slope_deg[~np.isnan(self.slope_deg)]
        valid_tri = self.tri_m[~np.isnan(self.tri_m)]

        return {
            "od_utm_origin_m": [round(ox, 1), round(oy, 1)],
            "od_utm_dest_m": [round(dx_pt, 1), round(dy_pt, 1)],
            "od_straight_dist_km": round(od_dist_m / 1000.0, 2),
            "origin_elev_m": round(o_elev, 1),
            "dest_elev_m": round(d_elev, 1),
            "od_elev_diff_m": round(abs(od_diff), 1),
            "od_avg_chord_grade_pct": round(od_chord_grade, 2),
            "min_elev_m": round(float(np.min(valid_elev)), 1),
            "max_elev_m": round(float(np.max(valid_elev)), 1),
            "relief_m": round(float(np.max(valid_elev) - np.min(valid_elev)), 1),
            "mean_slope_deg": round(float(np.mean(valid_slope)), 2),
            "p90_slope_deg": round(float(np.percentile(valid_slope, 90)), 2),
            "max_slope_deg": round(float(np.max(valid_slope)), 2),
            "mean_tri_m": round(float(np.mean(valid_tri)), 2),
            "p90_tri_m": round(float(np.percentile(valid_tri, 90)), 2),
            "grid_shape": [int(self.elev.shape[0]), int(self.elev.shape[1])],
            "resolution_m": [round(self.dx, 2), round(self.dy, 2)],
            "nodata_count": int(np.isnan(self.elev).sum()),
        }
