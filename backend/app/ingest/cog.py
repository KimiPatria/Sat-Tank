"""Windowed reads of Sentinel-2 COGs.

The whole point: a farm AOI is a few km wide, so we HTTP-range-read only that
window from each 100km cloud-optimized GeoTIFF — a few MB per scene instead of
~1 GB tiles. rasterio/GDAL handles the range requests.
"""

import math
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import from_bounds

from app.ingest.stac import SceneCandidate

# SCL classes that invalidate shadow measurement: cloud shadow (3), cloud
# medium/high probability (8, 9), thin cirrus (10).
SCL_BAD = (3, 8, 9, 10)

_GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": "TRUE",
}


@dataclass
class Chip:
    bands: dict[str, np.ndarray]  # red/green/blue/nir uint16, offset-corrected
    scl: np.ndarray  # uint8, upsampled to 10 m grid
    utm_bounds: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    epsg: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.bands["red"].shape

    @property
    def bad_frac(self) -> float:
        return float(np.isin(self.scl, SCL_BAD).mean())

    def rgb_u8(self) -> np.ndarray:
        """Display stretch: 0..3000 reflectance -> 0..255."""
        out = np.stack(
            [self.bands[b] for b in ("red", "green", "blue")], axis=-1
        ).astype(np.float32)
        return np.clip(out / 3000.0 * 255.0, 0, 255).astype(np.uint8)


def aoi_to_utm_bounds(
    bbox: tuple[float, float, float, float], epsg: int
) -> tuple[float, float, float, float]:
    lon_min, lat_min, lon_max, lat_max = bbox
    xs, ys = warp_transform(
        "EPSG:4326",
        f"EPSG:{epsg}",
        [lon_min, lon_min, lon_max, lon_max],
        [lat_min, lat_max, lat_min, lat_max],
    )
    # Snap outward to the 10 m pixel grid so band and SCL windows align.
    minx = math.floor(min(xs) / 10) * 10
    miny = math.floor(min(ys) / 10) * 10
    maxx = math.ceil(max(xs) / 10) * 10
    maxy = math.ceil(max(ys) / 10) * 10
    return minx, miny, maxx, maxy


def _read_window(href: str, bounds: tuple[float, float, float, float]) -> np.ndarray:
    minx, miny, maxx, maxy = bounds
    with rasterio.open(href) as src:
        window = from_bounds(minx, miny, maxx, maxy, src.transform)
        return src.read(1, window=window, boundless=True, fill_value=0)


def read_chip(cand: SceneCandidate, bbox: tuple[float, float, float, float]) -> Chip:
    bounds = aoi_to_utm_bounds(bbox, cand.epsg)
    bands: dict[str, np.ndarray] = {}
    with rasterio.Env(**_GDAL_ENV):
        for name in ("red", "green", "blue", "nir"):
            arr = _read_window(cand.assets[name], bounds).astype(np.int32)
            if not cand.boa_offset_applied:
                # Processing baseline >= 04.00 stores DN = reflectance*1e4 + 1000
                arr = arr - 1000
            bands[name] = np.clip(arr, 0, None).astype(np.uint16)
        scl20 = _read_window(cand.assets["scl"], bounds).astype(np.uint8)

    h, w = bands["red"].shape
    scl = np.repeat(np.repeat(scl20, 2, axis=0), 2, axis=1)[:h, :w]
    if scl.shape != (h, w):  # AOI at a tile edge can leave SCL short a row/col
        padded = np.zeros((h, w), dtype=np.uint8)
        padded[: scl.shape[0], : scl.shape[1]] = scl
        scl = padded
    return Chip(bands=bands, scl=scl, utm_bounds=bounds, epsg=cand.epsg)
