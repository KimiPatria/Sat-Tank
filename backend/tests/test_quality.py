"""Scene grading: unusable input must be called unusable, degraded input
degraded, and clean input left alone — the gate that keeps bad imagery from
becoming a confident number."""

from datetime import date

from app.cv.quality import grade_scene
from app.db.models import Measurement, Scene


def _scene(aoi_cloud_frac=0.0):
    return Scene(
        farm_id="cushing",
        stac_id="TEST",
        captured_on=date(2026, 1, 1),
        cloud_cover=1.0,
        aoi_cloud_frac=aoi_cloud_frac,
        sun_elevation=30.0,
        sun_azimuth=155.0,
        epsg=32614,
        utm_minx=0,
        utm_miny=0,
        utm_maxx=1000,
        utm_maxy=1000,
        width=100,
        height=100,
        chip_png="x.png",
        chip_npz="x.npz",
    )


def _m(fullness=0.5, quality=0.5, sigma=0.1, issues=""):
    return Measurement(
        scene_id=1,
        tank_id=1,
        crescent_px=3.0,
        fullness=fullness,
        fullness_sigma=sigma,
        quality=quality,
        issues=issues,
    )


def test_unmeasured_scene_is_unusable():
    g = grade_scene(_scene(), [])
    assert g["grade"] == "unusable"
    assert "unmeasured" in g["reasons"]


def test_cloudy_scene_is_unusable():
    ms = [_m() for _ in range(10)]
    g = grade_scene(_scene(aoi_cloud_frac=0.5), ms)
    assert g["grade"] == "unusable"
    assert any(r.startswith("aoi_cloud_frac") for r in g["reasons"])


def test_too_few_usable_tanks_is_unusable():
    ms = [_m() for _ in range(3)] + [_m(fullness=None, quality=0.0, sigma=None) for _ in range(7)]
    g = grade_scene(_scene(), ms)
    assert g["grade"] == "unusable"
    assert any("too_few_usable_tanks" in r for r in g["reasons"])


def test_partial_cloud_degrades():
    ms = [_m() for _ in range(10)]
    g = grade_scene(_scene(aoi_cloud_frac=0.2), ms)
    assert g["grade"] == "degraded"
    assert "partial_cloud" in g["reasons"]


def test_high_sigma_degrades():
    ms = [_m(sigma=0.6) for _ in range(10)]
    g = grade_scene(_scene(), ms)
    assert g["grade"] == "degraded"
    assert "high_measurement_sigma" in g["reasons"]


def test_clean_scene_is_good():
    ms = [_m() for _ in range(10)]
    g = grade_scene(_scene(), ms)
    assert g["grade"] == "good"
    assert g["reasons"] == []
    assert g["tanks_usable"] == 10
    assert g["median_fullness_sigma"] == 0.1


def test_issue_counts_rolled_up():
    ms = [_m(issues="cloud"), _m(issues="cloud,low_sun_sensitivity")] + [_m() for _ in range(6)]
    g = grade_scene(_scene(), ms)
    assert g["issue_counts"] == {"cloud": 2, "low_sun_sensitivity": 1}
