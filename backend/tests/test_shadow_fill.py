"""The estimator must recover fill level from synthetically rendered tanks
where the ground truth is known exactly — same shadow physics, rendered
forward, inverted by the estimator."""

import math

import numpy as np
import pytest

from app.cv.shadow_fill import (
    FREEBOARD_FULL_M,
    LEG_CLEARANCE_M,
    crescent_area,
    invert_crescent_area,
    measure_tank,
)
from app.cv.synthetic import render_tank


# ------------------------------------------------------------- pure geometry


def test_crescent_area_limits():
    assert crescent_area(50, 0) == 0.0
    assert crescent_area(50, 100) == pytest.approx(math.pi * 50**2)
    # monotonic in depth
    areas = [crescent_area(50, L) for L in np.linspace(0, 100, 30)]
    assert all(b >= a for a, b in zip(areas, areas[1:]))


@pytest.mark.parametrize("radius", [20.0, 45.0])
@pytest.mark.parametrize("depth", [1.0, 8.0, 25.0])
def test_invert_roundtrip(radius, depth):
    if depth >= 2 * radius:
        pytest.skip("beyond full shadow")
    area = crescent_area(radius, depth)
    assert invert_crescent_area(radius, area) == pytest.approx(depth, abs=1e-3)


# --------------------------------------------------------- synthetic imagery
# The renderer lives in app.cv.synthetic (shared with the validation sweep)
# so tests and the validation UI exercise the exact same forward physics.


@pytest.mark.parametrize("sun_azimuth", [155.0, 220.0])
def test_recovers_fill_ordering_and_values(sun_azimuth):
    shell = 12.0
    f_empty = shell - LEG_CLEARANCE_M
    results = {}
    for name, fullness_true in [("full", 1.0), ("half", 0.5), ("low", 0.1)]:
        freeboard = FREEBOARD_FULL_M + (1 - fullness_true) * (f_empty - FREEBOARD_FULL_M)
        img = render_tank(48, 24.0, 24.0, 5.0, sun_azimuth, 30.0, freeboard)
        m = measure_tank(img, None, 24.0, 24.0, 5.0, sun_azimuth, 30.0, shell)
        assert m.fullness is not None, m.issues
        assert m.quality > 0.15
        results[name] = m.fullness
        assert m.fullness == pytest.approx(fullness_true, abs=0.18), (
            f"{name}: got {m.fullness}, wanted {fullness_true}, issues={m.issues}"
        )
    assert results["full"] > results["half"] > results["low"]


def test_cloud_contamination_rejected():
    img = render_tank(48, 24.0, 24.0, 5.0, 180.0, 30.0, 5.0)
    scl_bad = np.zeros_like(img, dtype=bool)
    scl_bad[20:28, 20:28] = True  # cloud over the tank
    m = measure_tank(img, scl_bad, 24.0, 24.0, 5.0, 180.0, 30.0, 12.0)
    assert m.fullness is None
    assert "cloud" in m.issues
    assert m.quality == 0.0


def test_high_sun_flagged_insensitive():
    # At 70° elevation even an empty 12 m shell casts only a ~0.4 px shadow
    # sliver — the honest answer is "cannot measure", not a number.
    img = render_tank(40, 20.0, 20.0, 3.0, 180.0, 70.0, 6.0)
    m = measure_tank(img, None, 20.0, 20.0, 3.0, 180.0, 70.0, 12.0)
    assert "low_sun_sensitivity" in m.issues
    assert m.fullness is None
    assert m.quality == 0.0


def test_wrong_side_shadow_downweighted():
    # Render the shadow opposite the sun (as if azimuth were flipped): the
    # geometry check must flag it and crush the quality weight.
    img = render_tank(48, 24.0, 24.0, 5.0, 180.0, 30.0, 8.0)
    m = measure_tank(img, None, 24.0, 24.0, 5.0, 0.0, 30.0, 12.0)
    assert "geometry_mismatch" in m.issues
    assert m.quality <= 0.25


def test_chip_edge_rejected():
    img = np.full((30, 30), 1500.0, dtype=np.float32)
    m = measure_tank(img, None, 3.0, 3.0, 5.0, 180.0, 30.0, 12.0)
    assert m.fullness is None
    assert "chip_edge" in m.issues
