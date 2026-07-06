"""Synthetic tank renderer — the estimator's physics, run forward.

A pixel on the roof is lit iff moving toward the sun by L = f/tan(e) stays
inside the rim circle; supersampling then averages mixed pixels back to the
10 m sensor grid. Because ground truth is exact here, this renderer is the
only per-tank accuracy check the project can have (no public per-tank fill
data exists) — it feeds both the unit tests and the validation sweep the UI
exposes. It shares constants with shadow_fill.py so the two cannot drift.
"""

import math

import numpy as np

from app.cv.shadow_fill import FREEBOARD_FULL_M, RES_M, empty_freeboard, sun_unit_px


def freeboard_for_fullness(fullness: float, shell_height_m: float) -> float:
    """Invert the estimator's calibration: fullness (0..1) -> freeboard (m)."""
    f_empty = empty_freeboard(shell_height_m)
    return FREEBOARD_FULL_M + (1.0 - fullness) * (f_empty - FREEBOARD_FULL_M)


def render_tank(
    size: int,
    cx: float,
    cy: float,
    r_px: float,
    sun_azimuth: float,
    sun_elevation: float,
    freeboard_m: float,
    bg: float = 1500.0,
    roof: float = 2600.0,
    shadow: float = 450.0,
    supersample: int = 4,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Forward-render one floating-roof tank at sensor resolution.

    noise_sigma adds white sensor/texture noise (reflectance DN) after the
    mixed-pixel downsampling, which is where real chips differ from the
    clean geometry.
    """
    L_px = (freeboard_m / math.tan(math.radians(sun_elevation))) / RES_M
    ux, uy = sun_unit_px(sun_azimuth)
    n = size * supersample
    ys, xs = np.mgrid[0:n, 0:n] / supersample
    dx, dy = xs - cx, ys - cy
    in_disk = dx**2 + dy**2 <= r_px**2
    lit = (dx + L_px * ux) ** 2 + (dy + L_px * uy) ** 2 <= r_px**2
    img = np.full((n, n), bg, dtype=np.float32)
    img[in_disk] = shadow
    img[in_disk & lit] = roof
    # average supersamples back to sensor resolution (mixed pixels included)
    out = img.reshape(size, supersample, size, supersample).mean(axis=(1, 3))
    if noise_sigma > 0:
        rng = rng or np.random.default_rng(0)
        out = out + rng.normal(0.0, noise_sigma, out.shape).astype(np.float32)
    return out
