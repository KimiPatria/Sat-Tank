"""Backtest harness math on constructed series where the right answer is
known: a perfect draw->price-up world must score ~1.0, a coin-flip world must
be reported as indistinguishable from chance, and wide measurement CIs must
kill every signal. The harness's honesty is the feature under test."""

from datetime import date, timedelta

import pytest

from app.tools.backtest import backtest_index_signals

START = date(2025, 1, 6)


def _series(values, ci_half=0.002):
    return [
        {
            "date": (START + timedelta(weeks=i)).isoformat(),
            "value": v,
            "ci_low": v - ci_half,
            "ci_high": v + ci_half,
            "n_tanks": 30,
            "scene_id": i,
        }
        for i, v in enumerate(values)
    ]


def _prices(daily_closes_fn, days):
    return {
        "points": [
            {"date": (START + timedelta(days=i)).isoformat(), "close": daily_closes_fn(i)}
            for i in range(days)
        ]
    }


def test_perfect_draw_signal_scores_near_one(monkeypatch):
    # 30 weeks of steady draw; price rises every day -> every draw hits.
    values = [0.9 - 0.012 * i for i in range(30)]
    monkeypatch.setattr("app.cv.index.get_index_series", lambda farm_id: _series(values))
    monkeypatch.setattr(
        "app.tools.market.get_wti_prices",
        lambda start, end: _prices(lambda i: 60.0 + 0.1 * i, 30 * 7 + 40),
    )
    out = backtest_index_signals("cushing")
    assert out["n_signals"] == 26
    assert out["n_actionable"] == 26  # tight CIs: every move is real
    for h in ("7d", "14d", "28d"):
        s = out["scores_actionable_only"][h]
        assert s["hit_rate"] == 1.0
        assert s["distinguishable_from_chance"] is True
    assert "distinguishable" in out["verdict"]


def test_coin_flip_world_reported_honestly(monkeypatch):
    values = [0.9 - 0.012 * i for i in range(30)]
    monkeypatch.setattr("app.cv.index.get_index_series", lambda farm_id: _series(values))
    # price alternates up/down day to day: forward returns ~ arbitrary sign
    monkeypatch.setattr(
        "app.tools.market.get_wti_prices",
        lambda start, end: _prices(lambda i: 60.0 + (0.5 if i % 2 else -0.5), 30 * 7 + 40),
    )
    out = backtest_index_signals("cushing")
    dist = [
        out["scores_actionable_only"][h]["distinguishable_from_chance"]
        for h in ("7d", "14d", "28d")
    ]
    assert not any(dist)
    assert "coin flip" in out["verdict"]


def test_wide_measurement_ci_kills_signals(monkeypatch):
    values = [0.9 - 0.012 * i for i in range(30)]
    monkeypatch.setattr(
        "app.cv.index.get_index_series", lambda farm_id: _series(values, ci_half=0.4)
    )
    monkeypatch.setattr(
        "app.tools.market.get_wti_prices",
        lambda start, end: _prices(lambda i: 60.0 + 0.1 * i, 30 * 7 + 40),
    )
    out = backtest_index_signals("cushing")
    assert out["n_actionable"] == 0
    assert "cannot support directional price calls" in out["verdict"]


def test_too_short_series_returns_note(monkeypatch):
    monkeypatch.setattr(
        "app.cv.index.get_index_series", lambda farm_id: _series([0.5, 0.5, 0.5])
    )
    out = backtest_index_signals("cushing")
    assert "note" in out


def test_caveats_always_present(monkeypatch):
    values = [0.9 - 0.012 * i for i in range(30)]
    monkeypatch.setattr("app.cv.index.get_index_series", lambda farm_id: _series(values))
    monkeypatch.setattr(
        "app.tools.market.get_wti_prices",
        lambda start, end: _prices(lambda i: 60.0 + 0.1 * i, 30 * 7 + 40),
    )
    out = backtest_index_signals("cushing")
    assert any("overlap" in c for c in out["caveats"])
    assert any("transaction costs" in c for c in out["caveats"])
