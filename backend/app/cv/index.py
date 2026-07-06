"""Farm-level fullness index.

The single-tank estimate is noise at 10 m/px; the farm aggregate is the
product. Quality-weighted mean across tanks per scene, with a parametric
bootstrap CI (resampling tanks AND perturbing each draw by its measurement
sigma) so the interval reflects both who-was-measurable variance and the
per-tank error bars, not a vibe.
"""

from datetime import date

import numpy as np
from sqlmodel import delete, select

from app.db.models import FarmIndexPoint, Measurement, Scene
from app.db.session import session

MIN_QUALITY = 0.15
MIN_TANKS = 5
BOOTSTRAP_N = 300
DEFAULT_SIGMA = 0.15  # for rows measured before sigma existed


def _aggregate(
    values: np.ndarray, weights: np.ndarray, sigmas: np.ndarray
) -> tuple[float, float, float]:
    mean = float(np.average(values, weights=weights))
    rng = np.random.default_rng(0)  # deterministic CI for reproducible charts
    n = len(values)
    idx = rng.integers(0, n, size=(BOOTSTRAP_N, n))
    # Parametric part: each resampled tank is drawn from N(value, sigma),
    # clipped to the physical range, so measurement error widens the CI.
    drawn = np.clip(values[idx] + rng.standard_normal((BOOTSTRAP_N, n)) * sigmas[idx], 0.0, 1.0)
    boot = (drawn * weights[idx]).sum(axis=1) / weights[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return mean, float(lo), float(hi)


def compute_farm_index(farm_id: str) -> dict:
    """Recompute the whole index series for a farm (cheap: pure SQL + numpy).
    Scenes that contribute no point get a recorded skip reason — coverage
    gaps must be explainable, not silent."""
    from sqlalchemy import func

    with session() as s:
        scenes = s.exec(
            select(Scene).where(Scene.farm_id == farm_id).order_by(Scene.captured_on)
        ).all()
        scene_ids = [sc.id for sc in scenes]
        # Two set-based queries instead of hydrating every Measurement row:
        # per-scene totals (to tell "unmeasured" apart from "too few usable")
        # and the usable tuples the aggregate actually needs.
        totals = dict(
            s.exec(
                select(Measurement.scene_id, func.count())
                .where(Measurement.scene_id.in_(scene_ids))  # type: ignore[union-attr]
                .group_by(Measurement.scene_id)
            ).all()
        )
        usable_by_scene: dict[int, list[tuple]] = {}
        for sid, fullness, quality, sigma in s.exec(
            select(
                Measurement.scene_id,
                Measurement.fullness,
                Measurement.quality,
                Measurement.fullness_sigma,
            ).where(
                Measurement.scene_id.in_(scene_ids),  # type: ignore[union-attr]
                Measurement.quality > MIN_QUALITY,
                Measurement.fullness != None,  # noqa: E711
            )
        ).all():
            usable_by_scene.setdefault(sid, []).append((fullness, quality, sigma))

        s.exec(delete(FarmIndexPoint).where(FarmIndexPoint.farm_id == farm_id))
        points = 0
        for scene in scenes:
            ms = usable_by_scene.get(scene.id, [])
            if not totals.get(scene.id):
                scene.index_skip_reason = "unmeasured"
            elif len(ms) < MIN_TANKS:
                scene.index_skip_reason = f"too_few_usable_tanks({len(ms)}<{MIN_TANKS})"
            else:
                scene.index_skip_reason = None
            s.add(scene)
            if len(ms) < MIN_TANKS:
                continue
            values = np.array([m[0] for m in ms])
            weights = np.array([m[1] for m in ms])
            sigmas = np.array([m[2] if m[2] is not None else DEFAULT_SIGMA for m in ms])
            mean, lo, hi = _aggregate(values, weights, sigmas)
            s.add(
                FarmIndexPoint(
                    farm_id=farm_id,
                    captured_on=scene.captured_on,
                    scene_id=scene.id,
                    value=round(mean, 4),
                    ci_low=round(lo, 4),
                    ci_high=round(hi, 4),
                    n_tanks=len(ms),
                )
            )
            points += 1
        s.commit()
    return {"farm": farm_id, "index_points": points}


def get_index_series(
    farm_id: str, start: date | None = None, end: date | None = None
) -> list[dict]:
    with session() as s:
        q = select(FarmIndexPoint).where(FarmIndexPoint.farm_id == farm_id)
        if start:
            q = q.where(FarmIndexPoint.captured_on >= start)
        if end:
            q = q.where(FarmIndexPoint.captured_on <= end)
        rows = s.exec(q.order_by(FarmIndexPoint.captured_on)).all()
    return [
        {
            "date": r.captured_on.isoformat(),
            "value": r.value,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
            "n_tanks": r.n_tanks,
            "scene_id": r.scene_id,
        }
        for r in rows
    ]


def compute_anomalies(farm_id: str, z_threshold: float = 2.0) -> dict:
    """Week-over-week changes that stand out from the series' own volatility.
    This is what gives the agent something to autonomously chase.

    Each anomaly also reports whether the move exceeds the combined 95%
    measurement uncertainty of its two endpoints (from the bootstrap CI):
    a big z-score whose delta fits inside the error bars is probably the
    instrument, not the tanks."""
    series = get_index_series(farm_id)
    if len(series) < 6:
        return {"farm": farm_id, "anomalies": [], "note": "series too short"}
    values = np.array([p["value"] for p in series])
    # 1-sigma per point, recovered from the 95% bootstrap CI width.
    pt_sigma = np.array([(p["ci_high"] - p["ci_low"]) / 3.92 for p in series])
    deltas = np.diff(values)
    sigma = float(deltas.std()) or 1e-6
    anomalies = []
    for i, d in enumerate(deltas):
        if abs(d / sigma) < z_threshold:
            continue
        combined = float(np.hypot(pt_sigma[i], pt_sigma[i + 1])) or 1e-6
        anomalies.append(
            {
                "date": series[i + 1]["date"],
                "prev_date": series[i]["date"],
                "delta": round(float(d), 4),
                "z_score": round(float(d / sigma), 2),
                "direction": "draw" if d < 0 else "build",
                "delta_over_meas_sigma": round(abs(float(d)) / combined, 2),
                "exceeds_measurement_ci": bool(abs(d) > 1.96 * combined),
            }
        )
    recent = float(values[-4:].mean()) if len(values) >= 4 else float(values.mean())
    prior = float(values[-8:-4].mean()) if len(values) >= 8 else recent
    return {
        "farm": farm_id,
        "n_points": len(series),
        "latest": series[-1],
        "recent_trend": round(recent - prior, 4),
        "delta_sigma": round(sigma, 4),
        "anomalies": sorted(anomalies, key=lambda a: -abs(a["z_score"]))[:8],
    }
