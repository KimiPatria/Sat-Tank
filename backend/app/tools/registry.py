"""The agent's tool catalog.

Every tool is a plain synchronous function returning a JSON-serializable dict;
the orchestrator runs them in a thread and the planner LLM chooses among them
by name. Descriptions are written for the planner, not for humans — they are
the routing surface.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable

from sqlmodel import select

from app.config import get_settings


def _parse_date(v: str) -> date:
    return datetime.fromisoformat(v).date()


@dataclass
class ToolSpec:
    name: str
    description: str
    params: dict[str, str]  # name -> description (all strings; dates ISO)
    fn: Callable[..., dict]
    counts_against: str | None = None  # budget key, checked by the orchestrator


# ---------------------------------------------------------------- tool bodies


def get_fullness_series(farm_id: str, start_date: str = "", end_date: str = "") -> dict:
    from app.cv.index import compute_farm_index, get_index_series
    from app.db.models import Scene
    from app.db.session import session

    compute_farm_index(farm_id)  # cheap; keeps the series fresh after ingests
    series = get_index_series(
        farm_id,
        _parse_date(start_date) if start_date else None,
        _parse_date(end_date) if end_date else None,
    )
    if not series:
        return {"farm": farm_id, "n_points": 0, "note": "no index yet — ingest imagery first"}
    values = [p["value"] for p in series]
    # Coverage: scenes that were ingested but produced no index point are
    # data-quality gaps (cloud, high sun), not missing satellite passes —
    # the agent must not mistake a gated week for a quiet one.
    with session() as s:
        scenes = s.exec(select(Scene).where(Scene.farm_id == farm_id)).all()
    excluded: dict[str, int] = {}
    for sc in scenes:
        if sc.index_skip_reason:
            excluded[sc.index_skip_reason] = excluded.get(sc.index_skip_reason, 0) + 1
    return {
        "farm": farm_id,
        "n_points": len(series),
        "first_date": series[0]["date"],
        "last_date": series[-1]["date"],
        "min": min(values),
        "max": max(values),
        "latest_points": series[-12:],
        "coverage": {
            "scenes_ingested": len(scenes),
            "scenes_in_index": len(series),
            "scenes_excluded_by_quality_gate": excluded,
        },
        "ci_note": "ci_low/ci_high are 95% bounds from a parametric bootstrap that "
        "includes per-tank measurement sigma — ground confidence statements in them.",
    }


def compute_anomalies(farm_id: str, z_threshold: str = "2.0") -> dict:
    from app.cv.index import compute_anomalies as _anoms

    return _anoms(farm_id, float(z_threshold))


def fetch_imagery(farm_id: str, start_date: str, end_date: str) -> dict:
    from app.cv.index import compute_farm_index
    from app.cv.measure import measure_all_unmeasured
    from app.ingest.pipeline import ingest_farm

    result = ingest_farm(
        farm_id,
        _parse_date(start_date),
        _parse_date(end_date),
        max_new_scenes=get_settings().agent_max_new_scenes_per_run,
    )
    result["measurement"] = measure_all_unmeasured(farm_id)
    compute_farm_index(farm_id)
    return result


def inspect_scene(farm_id: str, target_date: str) -> dict:
    import numpy as np

    from app.db.models import Measurement, Scene
    from app.db.session import session

    from app.cv.quality import grade_scene

    want = _parse_date(target_date)
    with session() as s:
        scenes = s.exec(select(Scene).where(Scene.farm_id == farm_id)).all()
        if not scenes:
            return {"error": f"no scenes for {farm_id}"}
        scene = min(scenes, key=lambda sc: abs((sc.captured_on - want).days))
        ms = s.exec(select(Measurement).where(Measurement.scene_id == scene.id)).all()
    usable = [m for m in ms if m.fullness is not None and m.quality > 0.15]
    fullness = np.array([m.fullness for m in usable]) if usable else np.array([0.0])
    grade = grade_scene(scene, list(ms))
    return {
        "scene_id": scene.id,
        "date": scene.captured_on.isoformat(),
        "days_from_requested": (scene.captured_on - want).days,
        "cloud_cover_pct": scene.cloud_cover,
        "aoi_cloud_frac": scene.aoi_cloud_frac,
        "sun_elevation": scene.sun_elevation,
        "tanks_measured": len(ms),
        "tanks_usable": len(usable),
        "fullness_quartiles": [round(float(q), 3) for q in np.percentile(fullness, [25, 50, 75])],
        "issue_counts": grade["issue_counts"],
        "median_fullness_sigma": grade["median_fullness_sigma"],
        "quality_grade": grade["grade"],
        "quality_reasons": grade["reasons"],
        "in_index": scene.index_skip_reason is None,
        "index_skip_reason": scene.index_skip_reason,
        "grade_note": "unusable = treat as no data; degraded = weight conclusions "
        "accordingly and say so; good = trust the aggregate.",
    }


def get_oil_prices(start_date: str, end_date: str) -> dict:
    from app.tools.market import get_wti_prices

    result = get_wti_prices(_parse_date(start_date), _parse_date(end_date))
    pts = result.pop("points")
    result["weekly_closes"] = pts[:: max(1, len(pts) // 26)]  # condense for the LLM
    return result


def get_eia_storage(start_date: str, end_date: str) -> dict:
    from app.tools.market import get_eia_cushing_stocks

    result = get_eia_cushing_stocks(_parse_date(start_date), _parse_date(end_date))
    pts = result.pop("points")
    result["weekly_points"] = pts[:: max(1, len(pts) // 26)]
    return result


def correlate_with_eia(farm_id: str) -> dict:
    from app.tools.market import correlate_index_with_eia

    return correlate_index_with_eia(farm_id)


def search_news(query: str, start_date: str, end_date: str) -> dict:
    from app.tools.news import search_news as _search

    return _search(query, _parse_date(start_date), _parse_date(end_date))


def flag_for_review(scene_id: str, reason: str, tank_id: str = "") -> dict:
    from app.db.models import Detection
    from app.db.session import session

    with session() as s:
        q = select(Detection).where(Detection.scene_id == int(scene_id))
        if tank_id:
            q = q.where(Detection.tank_id == int(tank_id))
        rows = s.exec(q).all()
        if not rows:
            return {"flagged": 0, "note": "no detections matched"}
        for d in rows if tank_id else rows[:1]:
            d.status = "flagged"
            d.flag_reason = reason[:200]
            s.add(d)
        s.commit()
        return {"flagged": len(rows) if tank_id else 1, "scene_id": int(scene_id)}


TOOLS: list[ToolSpec] = [
    ToolSpec(
        "get_fullness_series",
        "Satellite-derived fullness index (0..1) time series for a farm: latest 12 points with 95% CI, plus coverage (how many ingested scenes were excluded by the data-quality gate and why). Start here to see what the data says.",
        {"farm_id": "farm slug, e.g. cushing", "start_date": "ISO date, optional", "end_date": "ISO date, optional"},
        get_fullness_series,
    ),
    ToolSpec(
        "compute_anomalies",
        "Week-over-week changes in the fullness index that are statistically unusual (z-scores), plus the recent trend. Use to decide what is worth investigating.",
        {"farm_id": "farm slug", "z_threshold": "float, default 2.0"},
        compute_anomalies,
    ),
    ToolSpec(
        "fetch_imagery",
        "Ingest new Sentinel-2 scenes for a date range (clearest per week), measure them, refresh the index. Budget-capped; use only to fill gaps around dates that matter.",
        {"farm_id": "farm slug", "start_date": "ISO date", "end_date": "ISO date"},
        fetch_imagery,
        counts_against="scenes",
    ),
    ToolSpec(
        "inspect_scene",
        "Data-quality drill-down for the scene nearest a date: a good/degraded/unusable grade with reasons, usable tank count, fullness quartiles, median measurement sigma, issue counts, cloud and sun conditions. Use before trusting an anomaly.",
        {"farm_id": "farm slug", "target_date": "ISO date"},
        inspect_scene,
    ),
    ToolSpec(
        "get_oil_prices",
        "Daily WTI spot prices at Cushing (condensed weekly) with % change over the range.",
        {"start_date": "ISO date", "end_date": "ISO date"},
        get_oil_prices,
    ),
    ToolSpec(
        "get_eia_storage",
        "EIA official weekly Cushing OK crude inventory (thousand barrels) — the ground truth for the cushing farm.",
        {"start_date": "ISO date", "end_date": "ISO date"},
        get_eia_storage,
    ),
    ToolSpec(
        "correlate_with_eia",
        "Pearson correlation between our satellite index and EIA ground truth (cushing only). The honesty check — report this number.",
        {"farm_id": "farm slug"},
        correlate_with_eia,
    ),
    ToolSpec(
        "search_news",
        "Full-text news search (GDELT) in a date window. Use to find real-world explanations for inventory anomalies: pipeline outages, OPEC decisions, price shocks.",
        {"query": "search terms", "start_date": "ISO date", "end_date": "ISO date"},
        search_news,
        counts_against="news",
    ),
    ToolSpec(
        "flag_for_review",
        "Flag a scene's detection(s) for human review when measurements look untrustworthy (e.g. geometry_mismatch issues). Give a concrete reason.",
        {"scene_id": "int, from inspect_scene", "reason": "why a human should look", "tank_id": "int, optional — omit to flag the scene's first detection"},
        flag_for_review,
    ),
]

TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def catalog_for_prompt() -> str:
    lines = []
    for t in TOOLS:
        params = ", ".join(f"{k} ({v})" for k, v in t.params.items())
        lines.append(f"- {t.name}: {t.description}\n  args: {params}")
    return "\n".join(lines)
