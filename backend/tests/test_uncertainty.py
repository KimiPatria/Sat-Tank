"""The reported fullness_sigma must be an honest error bar, not decoration:
checked for presence, monotonicity in noise, and — the real test — coverage
against synthetically rendered tanks where the true error is known exactly."""

import numpy as np

from app.cv.index import _aggregate
from app.cv.shadow_fill import measure_tank
from app.cv.synthetic import freeboard_for_fullness, render_tank

SHELL = 12.0
AZ = 155.0


def _measure(fullness, elev=30.0, r_px=5.0, noise=0.0, seed=0, size=48):
    img = render_tank(
        size,
        size / 2,
        size / 2,
        r_px,
        AZ,
        elev,
        freeboard_for_fullness(fullness, SHELL),
        noise_sigma=noise,
        rng=np.random.default_rng(seed),
    )
    return measure_tank(img, None, size / 2, size / 2, r_px, AZ, elev, SHELL)


def test_sigma_present_and_sane_on_clean_render():
    m = _measure(0.5)
    assert m.fullness is not None
    assert m.fullness_sigma is not None
    assert 0.0 < m.fullness_sigma <= 0.5  # informative, not absurd


def test_sigma_grows_with_sensor_noise():
    clean = _measure(0.5, noise=0.0)
    noisy = _measure(0.5, noise=80.0)
    assert clean.fullness_sigma is not None and noisy.fullness_sigma is not None
    assert noisy.fullness_sigma > clean.fullness_sigma


def test_refusals_have_no_sigma():
    # 70 deg sun: sub-pixel sliver, the estimator must refuse entirely.
    m = _measure(0.5, elev=70.0, r_px=3.0, size=40)
    assert m.fullness is None
    assert m.fullness_sigma is None


def test_sigma_coverage_on_synthetic_ground_truth():
    """Calibration: |true error| should fall within 1 sigma roughly 2/3 of the
    time and within 2 sigma almost always. Wide tolerances — the claim is
    'honest error bar', not 'perfectly Gaussian'."""
    errors, sigmas = [], []
    for fullness in (0.1, 0.3, 0.5, 0.7, 0.9):
        for noise in (20.0, 50.0, 80.0):
            for seed in range(6):
                m = _measure(fullness, noise=noise, seed=seed)
                if m.fullness is None or m.fullness_sigma is None:
                    continue
                errors.append(abs(m.fullness - fullness))
                sigmas.append(m.fullness_sigma)
    assert len(errors) >= 60  # the grid must mostly measure
    err, sig = np.array(errors), np.array(sigmas)
    cov1 = float(np.mean(err <= sig))
    cov2 = float(np.mean(err <= 2 * sig))
    assert cov1 >= 0.45, f"1-sigma coverage {cov1:.2f}: sigma is overconfident"
    assert cov1 <= 0.995, f"1-sigma coverage {cov1:.2f}: sigma is uselessly wide"
    assert cov2 >= 0.80, f"2-sigma coverage {cov2:.2f}"


def test_index_ci_widens_with_measurement_sigma():
    values = np.full(20, 0.5)
    weights = np.ones(20)
    _, lo_tight, hi_tight = _aggregate(values, weights, np.full(20, 0.01))
    _, lo_wide, hi_wide = _aggregate(values, weights, np.full(20, 0.30))
    assert (hi_wide - lo_wide) > (hi_tight - lo_tight) * 2
