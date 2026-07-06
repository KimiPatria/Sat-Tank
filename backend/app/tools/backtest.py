"""Backtesting harness: do the index's inventory-trend calls predict WTI?

The signal tested is the one the agent actually reasons from: the N-point
change in the farm fullness index. Classic inventory logic says a draw
(falling storage) is bullish for price and a build is bearish; each signal is
scored against the realized WTI move over 1/2/4-week horizons.

Honesty requirements, by design:
- A signal only counts as "actionable" when the index change exceeds the
  combined 95% measurement CI of its endpoints — otherwise we would be
  backtesting instrument noise.
- Hit rates come with Wilson 95% intervals; with a handful of signals the
  interval will usually straddle 0.5, and the verdict says so plainly.
- Consecutive signals overlap (weekly index, multi-week horizons), which
  inflates the effective sample; the payload carries that caveat rather than
  hiding it.

The deliverable is the harness. A weak or null edge at 10 m resolution and
~20 index points is the expected, honestly-reported outcome — not a failure.
"""

from datetime import date, timedelta

import numpy as np

TREND_POINTS = 4  # signal = index change over the last N index points
HORIZONS_DAYS = (7, 14, 28)


def _nearest_price(prices_by_ord: dict[int, float], target_ord: int, max_gap: int = 5) -> float | None:
    """Price at the trading day nearest the target date (weekends/holidays)."""
    for gap in range(max_gap + 1):
        for o in (target_ord + gap, target_ord - gap):
            if o in prices_by_ord:
                return prices_by_ord[o]
    return None


def backtest_index_signals(farm_id: str = "cushing") -> dict:
    from app.cv.index import get_index_series
    from app.cv.validation import wilson_interval
    from app.tools.market import get_wti_prices

    series = get_index_series(farm_id)
    if len(series) < TREND_POINTS + 2:
        return {
            "farm": farm_id,
            "note": f"need at least {TREND_POINTS + 2} index points, have {len(series)}",
        }

    start = date.fromisoformat(series[0]["date"])
    end = min(date.fromisoformat(series[-1]["date"]) + timedelta(days=max(HORIZONS_DAYS) + 7), date.today())
    prices = get_wti_prices(start, end)
    prices_by_ord = {
        date.fromisoformat(p["date"]).toordinal(): p["close"] for p in prices["points"]
    }

    signals = []
    for i in range(TREND_POINTS, len(series)):
        p_now, p_then = series[i], series[i - TREND_POINTS]
        delta = p_now["value"] - p_then["value"]
        # Combined 1-sigma of the two endpoints, from their bootstrap CIs.
        s_now = (p_now["ci_high"] - p_now["ci_low"]) / 3.92
        s_then = (p_then["ci_high"] - p_then["ci_low"]) / 3.92
        combined = float(np.hypot(s_now, s_then)) or 1e-6
        actionable = abs(delta) > 1.96 * combined
        direction = "draw" if delta < 0 else "build"
        hypothesis = "price_up" if direction == "draw" else "price_down"

        d0 = date.fromisoformat(p_now["date"]).toordinal()
        price_0 = _nearest_price(prices_by_ord, d0)
        fwd = {}
        for h in HORIZONS_DAYS:
            price_h = _nearest_price(prices_by_ord, d0 + h)
            if price_0 and price_h:
                ret = (price_h / price_0 - 1) * 100
                fwd[f"{h}d"] = {
                    "return_pct": round(ret, 2),
                    "hit": (ret > 0) == (hypothesis == "price_up") if ret != 0 else None,
                }
            else:
                fwd[f"{h}d"] = None  # forward window runs past available prices
        signals.append(
            {
                "date": p_now["date"],
                "index_change": round(delta, 4),
                "exceeds_measurement_ci": actionable,
                "direction": direction,
                "hypothesis": hypothesis,
                "forward": fwd,
            }
        )

    def _score(sig_subset: list[dict]) -> dict:
        out = {}
        for h in HORIZONS_DAYS:
            key = f"{h}d"
            scored = [
                s["forward"][key]
                for s in sig_subset
                if s["forward"].get(key) and s["forward"][key]["hit"] is not None
            ]
            n, hits = len(scored), sum(1 for f in scored if f["hit"])
            lo, hi = wilson_interval(hits, n)
            rets = [f["return_pct"] for f in scored]
            out[key] = {
                "n": n,
                "hits": hits,
                "hit_rate": round(hits / n, 3) if n else None,
                "hit_rate_ci95": [round(lo, 3), round(hi, 3)],
                "mean_fwd_return_pct": round(float(np.mean(rets)), 2) if rets else None,
                "distinguishable_from_chance": bool(n and (lo > 0.5 or hi < 0.5)),
            }
        return out

    actionable = [s for s in signals if s["exceeds_measurement_ci"]]
    all_scores = _score(signals)
    act_scores = _score(actionable)

    def _verdict() -> str:
        distinguishable = [h for h, v in act_scores.items() if v["distinguishable_from_chance"]]
        if not actionable:
            return (
                "no signal ever exceeded the measurement CI — at this resolution and "
                "sample size the index cannot support directional price calls"
            )
        if distinguishable:
            return (
                f"hit rate distinguishable from chance at {', '.join(distinguishable)} — "
                "interesting, but treat with suspicion at this sample size (overlapping "
                "windows inflate n)"
            )
        return (
            "no horizon shows a hit rate distinguishable from a coin flip — the harness "
            "works, the edge does not exist at this resolution/sample size"
        )

    return {
        "farm": farm_id,
        "signal_definition": f"{TREND_POINTS}-point index change; actionable when |change| > "
        "combined 95% measurement CI of the endpoints; draw=>price_up, build=>price_down",
        "n_index_points": len(series),
        "n_signals": len(signals),
        "n_actionable": len(actionable),
        "scores_all_signals": all_scores,
        "scores_actionable_only": act_scores,
        "verdict": _verdict(),
        "caveats": [
            "consecutive signals share index points and price windows (overlap) — the "
            "effective sample is smaller than n",
            "the index is relative and seasonal coverage gaps remove exactly the "
            "high-sun weeks; missingness is not random",
            "no transaction costs, no sizing — this measures information, not a strategy",
        ],
        "signals": signals,
    }