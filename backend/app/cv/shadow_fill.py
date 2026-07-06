"""Floating-roof fill estimation from the internal rim shadow.

Physics: a floating roof sits on the oil, so the tank's rim casts a crescent
shadow onto the roof that grows as the level drops. With sun elevation e and
freeboard f (rim-to-roof distance), the shadow reaches L = f / tan(e) metres
in from the up-sun edge. The shadowed region of a disk of radius R is
    shadow(L) = disk  \\  (disk translated L down-sun)
whose area has a closed form, so a measured shadow area inverts to L, then to
freeboard, then to a 0..1 fullness.

Honest limitation, by design: at Sentinel-2's 10 m/px the crescent is only
1–8 px, so any single tank is noise. Every measurement carries a quality
weight, and only the farm-level aggregate (see index.py) is treated as signal.
"""

import math
from dataclasses import dataclass, field

import numpy as np

RES_M = 10.0  # Sentinel-2 visible/NIR resolution

# Below this many pixels of empty-tank shadow depth the crescent is a
# sub-pixel sliver that mixed pixels erase — the estimator refuses. Policy
# constant, imported by the validation sweep so its refusal check tracks it.
SENSITIVITY_GATE_PX = 0.7

# Fullness calibration constants (documented assumptions, not measurements):
# even a full tank has ~0.5 m of rim above the roof; roofs land on legs
# ~1 m above the floor, so usable travel is shell height minus ~1 m.
FREEBOARD_FULL_M = 0.5
LEG_CLEARANCE_M = 1.0

MIN_QUALITY = 1e-3

# Error-model constants, calibrated so the +/-1-sigma interval has honest
# coverage on synthetic renders (see tests/test_uncertainty.py).
# Three error sources on the measured area:
#  - white sensor/texture noise, accumulated over the accumulation zone;
#  - a quantization floor;
#  - the dominant one: correlated unmixing model error along the crescent
#    front (mixed-pixel modelling, the 0.08 noise floor clipping real signal).
#    It scales with the front's chord length, NOT sqrt(pixels), because model
#    bias is coherent along the front — empirically ~0.18 px^2 of area error
#    per pixel of chord, nearly independent of sensor noise.
SIGMA_CAL = 1.2
AREA_QUANT_VAR_PX2 = 0.25  # (0.5 px)^2 mixed-pixel quantization floor
SYS_AREA_PER_CHORD_PX = 0.18
# Noise does not only accumulate per pixel: it also shifts the lit/background
# reference levels (order statistics), which moves EVERY zone pixel's weight
# coherently. Factor calibrated on the synthetic sweep at noise 0..80 DN.
NOISE_COHERENCE_AMP = 2.0


def crescent_area(radius_m: float, depth_m: float) -> float:
    """Shadow area (m^2) in a disk of radius R when shadow depth along the sun
    direction is L. Closed form: disk minus the lens-shaped lit region, where
    the lit region is the disk intersected with itself translated by L."""
    r, L = radius_m, max(0.0, depth_m)
    if L <= 0:
        return 0.0
    if L >= 2 * r:
        return math.pi * r * r
    lens = 2 * r * r * math.acos(L / (2 * r)) - (L / 2) * math.sqrt(4 * r * r - L * L)
    return math.pi * r * r - lens


def invert_crescent_area(radius_m: float, area_m2: float) -> float:
    """Numerically invert crescent_area -> shadow depth L (bisection; the
    function is strictly monotonic in L)."""
    area = min(max(area_m2, 0.0), math.pi * radius_m**2)
    lo, hi = 0.0, 2 * radius_m
    for _ in range(60):
        mid = (lo + hi) / 2
        if crescent_area(radius_m, mid) < area:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def empty_freeboard(shell_height_m: float) -> float:
    """Freeboard of an empty tank: roof on legs, ~1 m above the floor."""
    return max(shell_height_m - LEG_CLEARANCE_M, FREEBOARD_FULL_M + 0.1)


def sun_unit_px(sun_azimuth_deg: float) -> tuple[float, float]:
    """Unit vector pointing TOWARD the sun in pixel coords (x=east, y=south)."""
    az = math.radians(sun_azimuth_deg)
    return math.sin(az), -math.cos(az)


@dataclass
class TankMeasurement:
    crescent_px: float = 0.0
    shadow_depth_m: float | None = None
    freeboard_m: float | None = None
    fullness: float | None = None
    fullness_sigma: float | None = None  # 1-sigma error, propagated from area noise
    quality: float = 0.0
    issues: list[str] = field(default_factory=list)

    def failed(self, issue: str) -> "TankMeasurement":
        self.issues.append(issue)
        self.quality = 0.0
        self.fullness = None
        return self


def measure_tank(
    brightness: np.ndarray,
    scl_bad: np.ndarray | None,
    cx: float,
    cy: float,
    radius_px: float,
    sun_azimuth: float,
    sun_elevation: float,
    shell_height_m: float,
) -> TankMeasurement:
    """Estimate fullness for one tank on one chip.

    brightness: float array (mean of R,G,B,NIR reflectance).
    scl_bad: bool array marking cloud/cloud-shadow pixels, or None.
    """
    m = TankMeasurement()
    h, w = brightness.shape
    r = radius_px
    radius_m = r * RES_M

    half = max(2 * r, r + 4)  # room for the background ring
    x0, x1 = int(cx - half), int(math.ceil(cx + half)) + 1
    y0, y1 = int(cy - half), int(math.ceil(cy + half)) + 1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return m.failed("chip_edge")

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    # Fractional pixel-in-disk coverage (linear ramp across the rim). The
    # crescent hugs the rim, so rim pixels ARE the signal — they must be
    # modelled, not discarded.
    cov_disk = np.clip(r - dist + 0.5, 0.0, 1.0)
    core = dist <= max(r - 1.0, 0.8)
    n_disk = float(cov_disk.sum())
    if core.sum() < 4:
        return m.failed("tank_too_small")

    if scl_bad is not None and scl_bad[y0:y1, x0:x1][cov_disk > 0.3].any():
        return m.failed("cloud")

    # Sensitivity gate on shadow WIDTH, not area: the crescent of an empty
    # tank is L_empty = f_empty / tan(e) metres deep. If that is under ~0.7 px
    # the signal is a sub-pixel sliver that mixed pixels erase — at high sun
    # the honest answer is "cannot measure", not a number. (This is why the
    # index has seasonal coverage gaps at 10 m resolution.)
    elev = math.radians(sun_elevation)
    f_empty = empty_freeboard(shell_height_m)
    l_empty_px = (f_empty / math.tan(elev)) / RES_M
    if l_empty_px < SENSITIVITY_GATE_PX:
        return m.failed("low_sun_sensitivity")

    win = brightness[y0:y1, x0:x1].astype(np.float32)
    lit_ref = float(np.percentile(win[core], 85))
    if lit_ref <= 1.0:
        return m.failed("no_signal")
    ring = (dist > r + 0.7) & (dist <= r + 3.0)
    bg_ref = float(np.median(win[ring])) if ring.any() else lit_ref

    # Linear unmixing. A pixel is a mix of shadowed roof, lit roof and
    # background:  b = c_sh*shadow + (c_disk - c_sh)*lit + (1 - c_disk)*bg,
    # so the shadow coverage is the brightness deficit against the expected
    # fully-lit value. This recovers thin crescents that any threshold would
    # miss (a 1 px sliver lives entirely in mixed pixels); shadows reflect
    # ~20% of the lit roof. A noise floor keeps roof texture from
    # accumulating into fake area.
    shadow_ref = 0.2 * lit_ref
    expected_lit = cov_disk * lit_ref + (1.0 - cov_disk) * bg_ref
    raw_weights = (expected_lit - win) / (lit_ref - shadow_ref)
    weights = np.minimum(np.clip(raw_weights, 0.0, 1.0), cov_disk)
    weights[weights < 0.08] = 0.0

    # The physical crescent can only occupy a band of depth <= L_empty along
    # the UP-SUN rim. Everything else dark is contamination — chiefly the
    # tank's own external wall shadow bleeding into down-sun rim pixels
    # (20 m+ on the ground at winter sun; it dwarfs the roof signal if
    # counted). Restrict accumulation to the physically possible zone.
    ux, uy = sun_unit_px(sun_azimuth)
    along_sun = (xx - cx) * ux + (yy - cy) * uy
    l_max_px = 1.4 * l_empty_px + 1.0
    crescent_zone = along_sun >= (r - l_max_px)
    zoned = np.where(crescent_zone, weights, 0.0)
    area_px = float(zoned.sum())
    m.crescent_px = round(area_px, 2)

    # Wrong-side check on INTERIOR pixels only (rim mixing is expected; dark
    # roof interior opposite the sun is not a shadow — sludge, dark paint, or
    # a mislocated tank). Flag it for human review rather than reporting it.
    interior = cov_disk >= 0.999
    anti_area = float(weights[interior & (along_sun <= -(r - l_max_px))].sum())
    if anti_area > 1.5 * max(area_px, 0.5):
        m.issues.append("geometry_mismatch")
    depth_m = invert_crescent_area(radius_m, area_px * RES_M**2)
    freeboard = depth_m * math.tan(elev)
    m.shadow_depth_m = round(depth_m, 2)
    m.freeboard_m = round(freeboard, 2)

    span = f_empty - FREEBOARD_FULL_M
    fullness = 1.0 - (freeboard - FREEBOARD_FULL_M) / span
    if fullness < -0.35:
        # Far more shadow than an empty tank could cast — not a roof signal.
        m.issues.append("shadow_overflow")
    m.fullness = round(min(max(fullness, 0.0), 1.0), 3)

    # 1-sigma measurement error, propagated through the same geometry that
    # produced the estimate. Per-pixel unmixing noise is self-estimated from
    # interior pixels outside the physically possible crescent zone (they
    # should carry zero shadow weight; their robust spread is this chip's
    # noise level). dA/dL of the crescent closed form is the chord
    # sqrt(4r^2 - L^2): area noise -> depth noise -> tan(e) -> freeboard
    # span -> fullness units. Sigma of 1.0 means "uninformative".
    calm = interior & ~crescent_zone
    if int(calm.sum()) >= 8:
        resid = raw_weights[calm]
        sigma_w = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        sigma_w = max(sigma_w, 0.02)
    else:
        sigma_w = 0.10  # tank too small to self-estimate; typical chip noise
    n_zone = float(((cov_disk > 0) & crescent_zone).sum())
    # Chord floors at half a pixel: past that the geometry has no sensitivity
    # left (shadow saturation) and the sigma cap takes over.
    chord_m = math.sqrt(max(4 * radius_m**2 - depth_m**2, (0.5 * RES_M) ** 2))
    var_area_px2 = (
        NOISE_COHERENCE_AMP**2 * n_zone * sigma_w**2
        + AREA_QUANT_VAR_PX2
        + (SYS_AREA_PER_CHORD_PX * chord_m / RES_M) ** 2
    )
    sigma_area_m2 = SIGMA_CAL * math.sqrt(var_area_px2) * RES_M**2
    sigma_fullness = (sigma_area_m2 / chord_m) * math.tan(elev) / span
    m.fullness_sigma = round(min(sigma_fullness, 1.0), 3)

    # More px of measurable shadow travel -> more trust; bigger tanks -> more trust.
    quality = min(max((l_empty_px - 0.5) / 2.0, 0.0), 1.0)
    quality *= min(1.0, float(n_disk) / 30.0)
    if sun_elevation < 15.0:
        m.issues.append("sun_too_low")  # neighbour shadows contaminate
        quality *= 0.3
    if "geometry_mismatch" in m.issues:
        quality *= 0.2
    if "shadow_overflow" in m.issues:
        quality *= 0.2
    m.quality = round(max(quality, MIN_QUALITY), 3)
    return m
