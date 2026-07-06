"""The validation sweep must itself be validated: refusals fire where the
physics says they must, accuracy summaries are computed on real recoveries,
and the enhancement A/B produces a paired verdict rather than an opinion."""

import numpy as np
import pytest

from app.cv.validation import (
    eia_comparison,
    render_case_png,
    run_synthetic_sweep,
    wilson_interval,
)


@pytest.fixture(scope="module")
def sweep():
    return run_synthetic_sweep()  # deterministic; ~seconds


def test_sweep_shape(sweep):
    n = (
        len(sweep["grid"]["fullness"])
        * len(sweep["grid"]["sun_elevation"])
        * len(sweep["grid"]["radius_px"])
        * len(sweep["grid"]["noise_sigma"])
    )
    assert len(sweep["cases"]) == n
    assert {"base", "enhanced", "enhancement"} <= set(sweep["summary"].keys())


def test_refusals_align_with_physics(sweep):
    s = sweep["summary"]["base"]
    assert s["refusal_alignment"] >= 0.9, (
        "estimator refusal disagrees with the physics gate on >10% of cases"
    )


def test_base_accuracy_within_documented_tolerance(sweep):
    s = sweep["summary"]["base"]
    assert s["n_measured"] > 100
    # test_shadow_fill pins single clean tanks at 0.18 abs; the sweep spans
    # noise up to 80 DN, so the aggregate MAE bound is looser but still real.
    assert s["mae"] < 0.25
    assert abs(s["bias"]) < 0.15


def test_sigma_coverage_reported(sweep):
    s = sweep["summary"]["base"]
    assert "sigma_coverage_1s" in s and "sigma_coverage_2s" in s
    assert s["sigma_coverage_2s"] >= 0.8


def test_enhancement_verdict_is_paired_evidence(sweep):
    e = sweep["summary"]["enhancement"]
    assert e["n_paired"] > 50
    assert "verdict" in e and "mae_delta" in e
    # both directions must remain reportable; the verdict must not be
    # hard-coded optimism
    assert e["mae_base"] > 0 and e["mae_enhanced"] > 0


def test_case_png_renders(sweep):
    png = render_case_png(0)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    enhanced = render_case_png(0, enhanced=True)
    assert enhanced[:8] == b"\x89PNG\r\n\x1a\n"
    assert png != enhanced
    with pytest.raises(ValueError):
        render_case_png(10**6)


def test_wilson_interval_sanity():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    lo_big, hi_big = wilson_interval(90, 100)
    assert lo_big > 0.8
    lo0, _ = wilson_interval(0, 10)
    assert lo0 == pytest.approx(0.0, abs=0.01)


def test_eia_comparison_guards(monkeypatch):
    assert "note" in eia_comparison("jurong")
    monkeypatch.setattr("app.cv.index.get_index_series", lambda farm_id: [])
    assert "note" in eia_comparison("cushing")


def test_eia_comparison_stats(monkeypatch):
    """Directional agreement and correlation on a constructed pair of series
    that agree perfectly — no network, EIA response faked."""
    dates = [f"2026-{m:02d}-01" for m in range(1, 11)]
    vals = [0.2, 0.3, 0.25, 0.4, 0.5, 0.45, 0.6, 0.7, 0.65, 0.8]
    series = [
        {"date": d, "value": v, "ci_low": v - 0.02, "ci_high": v + 0.02, "n_tanks": 30, "scene_id": i}
        for i, (d, v) in enumerate(zip(dates, vals))
    ]
    monkeypatch.setattr("app.cv.index.get_index_series", lambda farm_id: series)
    monkeypatch.setattr(
        "app.tools.market.get_eia_cushing_stocks",
        lambda start, end: {
            "points": [{"date": d, "kbbl": 20000 + 10000 * v} for d, v in zip(dates, vals)]
        },
    )
    out = eia_comparison("cushing")
    assert out["aligned_pairs"] == 10
    assert out["pearson_r"] == pytest.approx(1.0, abs=0.01)
    assert out["direction_agreement"] == 1.0
    assert out["direction_ci95"][0] > 0.5
    assert len(out["overlay"]) == 10
