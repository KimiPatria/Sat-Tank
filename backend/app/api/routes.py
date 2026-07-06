"""HTTP API. The contract the frontend is built against — see docs/architecture.md."""

import asyncio
import json
import uuid
from datetime import date

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlmodel import select

from app.agent.events import BUS
from app.agent.orchestrator import run_investigation
from app.config import get_settings
from app.db.models import (
    Correction,
    Detection,
    Farm,
    FarmIndexPoint,
    Measurement,
    Run,
    RunEvent,
    Scene,
    Tank,
)
from app.db.session import session

router = APIRouter(prefix="/api")


# ------------------------------------------------------------------- runs


class RunRequest(BaseModel):
    farm_id: str = "cushing"
    question: str = ""


DEFAULT_QUESTION = (
    "Investigate the current crude storage situation at {farm}: what is the "
    "fullness trend, is it consistent with ground truth and market context, "
    "and did anything anomalous happen recently that deserves attention?"
)


@router.post("/runs")
async def create_run(req: RunRequest) -> dict:
    with session() as s:
        if s.get(Farm, req.farm_id) is None:
            raise HTTPException(404, f"unknown farm {req.farm_id}")
        run = Run(
            id=uuid.uuid4().hex,
            farm_id=req.farm_id,
            question=req.question.strip() or DEFAULT_QUESTION.format(farm=req.farm_id),
        )
        s.add(run)
        s.commit()
        run_id = run.id
    asyncio.create_task(run_investigation(run_id))
    return {"run_id": run_id}


@router.get("/runs")
def list_runs() -> list[dict]:
    with session() as s:
        runs = s.exec(select(Run).order_by(Run.created_at.desc())).all()  # type: ignore[union-attr]
    return [
        {
            "id": r.id,
            "farm_id": r.farm_id,
            "question": r.question,
            "status": r.status,
            "verdict": r.verdict,
            "cross_verdict": r.cross_verdict,
            "created_at": r.created_at.isoformat(),
        }
        for r in runs
    ]


@router.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    with session() as s:
        run = s.get(Run, run_id)
        if run is None:
            raise HTTPException(404, "no such run")
    return {
        "id": run.id,
        "farm_id": run.farm_id,
        "question": run.question,
        "status": run.status,
        "verdict": run.verdict,
        "cross_verdict": run.cross_verdict,
        "report_md": run.report_md,
        "created_at": run.created_at.isoformat(),
    }


@router.get("/runs/{run_id}/events")
async def stream_events(run_id: str):
    """SSE: replay persisted events, then stream live ones until terminal.

    Subscribe BEFORE replaying so no event can fall between the two phases;
    duplicates are filtered by sequence number.
    """
    with session() as s:
        run = s.get(Run, run_id)
        if run is None:
            raise HTTPException(404, "no such run")

    async def gen():
        queue = BUS.subscribe(run_id)
        try:
            last_seq = 0
            with session() as s:
                rows = s.exec(
                    select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.seq)  # type: ignore[arg-type]
                ).all()
            terminal = False
            for row in rows:
                event = {
                    "run_id": run_id,
                    "seq": row.seq,
                    "type": row.type,
                    "payload": json.loads(row.payload),
                    "ts": row.ts.isoformat(),
                }
                last_seq = row.seq
                terminal = _is_terminal(event)
                yield f"data: {json.dumps(event)}\n\n"
            while not terminal:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if event["seq"] <= last_seq:
                    continue
                last_seq = event["seq"]
                terminal = _is_terminal(event)
                yield f"data: {json.dumps(event, default=str)}\n\n"
        finally:
            BUS.unsubscribe(run_id, queue)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _is_terminal(event: dict) -> bool:
    return event["type"] == "status" and event["payload"].get("state") in ("completed", "failed")


# ------------------------------------------------------------------- farms


@router.get("/farms")
def list_farms() -> list[dict]:
    with session() as s:
        farms = s.exec(select(Farm)).all()
        out = []
        for f in farms:
            latest = s.exec(
                select(FarmIndexPoint)
                .where(FarmIndexPoint.farm_id == f.id)
                .order_by(FarmIndexPoint.captured_on.desc())  # type: ignore[union-attr]
            ).first()
            n_scenes = len(s.exec(select(Scene.id).where(Scene.farm_id == f.id)).all())
            n_tanks = len(s.exec(select(Tank.id).where(Tank.farm_id == f.id)).all())
            out.append(
                {
                    "id": f.id,
                    "name": f.name,
                    "country": f.country,
                    "n_scenes": n_scenes,
                    "n_tanks": n_tanks,
                    "latest_index": (
                        {
                            "date": latest.captured_on.isoformat(),
                            "value": latest.value,
                            "ci_low": latest.ci_low,
                            "ci_high": latest.ci_high,
                            "n_tanks": latest.n_tanks,
                        }
                        if latest
                        else None
                    ),
                }
            )
    return out


@router.get("/farms/{farm_id}/index")
def farm_index(farm_id: str, start: date | None = None, end: date | None = None) -> list[dict]:
    from app.cv.index import get_index_series

    return get_index_series(farm_id, start, end)


@router.get("/farms/{farm_id}/scenes")
def farm_scenes(farm_id: str) -> list[dict]:
    with session() as s:
        scenes = s.exec(
            select(Scene).where(Scene.farm_id == farm_id).order_by(Scene.captured_on)  # type: ignore[arg-type]
        ).all()
    return [
        {
            "id": sc.id,
            "date": sc.captured_on.isoformat(),
            "cloud_cover": sc.cloud_cover,
            "aoi_cloud_frac": sc.aoi_cloud_frac,
            "sun_elevation": sc.sun_elevation,
            "sun_azimuth": sc.sun_azimuth,
            "width": sc.width,
            "height": sc.height,
        }
        for sc in scenes
    ]


# ------------------------------------------------------------------- scenes


@router.get("/scenes/{scene_id}/image")
def scene_image(scene_id: int, enhanced: bool = False):
    with session() as s:
        scene = s.get(Scene, scene_id)
    if scene is None:
        raise HTTPException(404, "no such scene")
    path = get_settings().data_dir / scene.chip_png
    if not path.exists():
        raise HTTPException(404, "chip file missing")
    if not enhanced:
        return FileResponse(path, media_type="image/png")
    # Same unsharp operator the A/B measurement path uses — the toggle must
    # show exactly what the estimator would see.
    import io

    import numpy as np
    from PIL import Image
    from fastapi.responses import Response

    from app.cv.enhance import unsharp_rgb

    rgb = np.asarray(Image.open(path).convert("RGB"))
    buf = io.BytesIO()
    Image.fromarray(unsharp_rgb(rgb)).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@router.get("/scenes/{scene_id}/ab_compare")
def scene_ab_compare(scene_id: int) -> dict:
    """Measure every visible tank twice — raw vs unsharp-enhanced — without
    persisting anything. Recomputes live (~a few seconds for a full farm)."""
    from app.cv.measure import measure_scene_ab

    try:
        return measure_scene_ab(scene_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/scenes/{scene_id}/detections")
def scene_detections(scene_id: int) -> dict:
    with session() as s:
        scene = s.get(Scene, scene_id)
        if scene is None:
            raise HTTPException(404, "no such scene")
        dets = s.exec(select(Detection).where(Detection.scene_id == scene_id)).all()
        measures = {
            m.tank_id: m
            for m in s.exec(select(Measurement).where(Measurement.scene_id == scene_id)).all()
        }
    return {
        "scene": {
            "id": scene.id,
            "farm_id": scene.farm_id,
            "date": scene.captured_on.isoformat(),
            "width": scene.width,
            "height": scene.height,
            "sun_elevation": scene.sun_elevation,
            "sun_azimuth": scene.sun_azimuth,
        },
        "detections": [
            {
                "id": d.id,
                "tank_id": d.tank_id,
                "x": d.x,
                "y": d.y,
                "w": d.w,
                "h": d.h,
                "confidence": d.confidence,
                "source": d.source,
                "status": d.status,
                "flag_reason": d.flag_reason,
                "measurement": (
                    {
                        "fullness": m.fullness,
                        "fullness_sigma": m.fullness_sigma,
                        "quality": m.quality,
                        "crescent_px": m.crescent_px,
                        "issues": m.issues,
                    }
                    if (m := measures.get(d.tank_id))
                    else None
                ),
            }
            for d in dets
        ],
    }


# ------------------------------------------------------------------- review


def _review_priority(d: Detection, m: Measurement | None) -> tuple[float, list[str]]:
    """Expected review value: how likely this detection/measurement is wrong,
    weighted so a reviewer's first clicks are the most informative ones
    (active learning), not just the most recent."""
    score, why = 0.0, []
    if d.status == "flagged":
        score += 1.0
        why.append("flagged")
    if m is not None:
        issues = set(filter(None, m.issues.split(",")))
        if "geometry_mismatch" in issues:
            score += 0.6
            why.append("geometry_mismatch")
        if "shadow_overflow" in issues:
            score += 0.3
            why.append("shadow_overflow")
        if m.fullness is not None:
            # Least-confident measurements first: quality 0.5+ contributes 0.
            score += max(0.0, 0.5 - m.quality)
            if m.quality <= 0.25:
                why.append(f"low_quality({m.quality})")
            if m.fullness_sigma is not None and m.fullness_sigma >= 0.35:
                score += 0.3 * min(m.fullness_sigma, 1.0)
                why.append(f"high_sigma({m.fullness_sigma})")
    return round(score, 3), why


@router.get("/review/queue")
def review_queue(limit: int = 50, include_low_confidence: bool = True) -> list[dict]:
    """Least-trustworthy first: all flagged detections, plus (optionally) the
    lowest-quality unreviewed measurements — ordered by review priority, not
    date. Reviewing the top of this list corrects the most model error per
    click and produces the most valuable training labels."""
    from sqlalchemy import and_

    base = (
        select(Detection, Scene, Measurement)
        .join(Scene, Detection.scene_id == Scene.id)  # type: ignore[arg-type]
        .join(
            Measurement,
            and_(
                Measurement.scene_id == Detection.scene_id,
                Measurement.tank_id == Detection.tank_id,
            ),
            isouter=True,
        )
    )
    with session() as s:
        flagged_rows = list(s.exec(base.where(Detection.status == "flagged")).all())
        auto_rows = []
        if include_low_confidence:
            auto_rows = list(
                s.exec(
                    base.where(
                        Detection.status == "auto",
                        Measurement.fullness != None,  # noqa: E711
                    )
                    .order_by(Measurement.quality)  # type: ignore[arg-type]
                    .limit(limit)
                ).all()
            )

    def _entry(d: Detection, sc: Scene, m: Measurement | None) -> dict:
        priority, reasons = _review_priority(d, m)
        return {
            "detection_id": d.id,
            "scene_id": sc.id,
            "farm_id": sc.farm_id,
            "date": sc.captured_on.isoformat(),
            "x": d.x,
            "y": d.y,
            "w": d.w,
            "h": d.h,
            "source": d.source,
            "status": d.status,
            "flag_reason": d.flag_reason,
            "priority": priority,
            "priority_reasons": reasons,
            "measurement": (
                {
                    "fullness": m.fullness,
                    "fullness_sigma": m.fullness_sigma,
                    "quality": m.quality,
                    "issues": m.issues,
                }
                if m
                else None
            ),
        }

    # Flagged detections are NEVER truncated — "every flagged item reaches a
    # human" is an invariant; the limit only caps the low-confidence extras.
    flagged = [_entry(*row) for row in flagged_rows]
    extras = [_entry(*row) for row in auto_rows][: max(0, limit - len(flagged))]
    queue = flagged + extras
    # Priority first; newest scene first among equals (fresh flags gate the
    # current index point, stale ones don't).
    queue.sort(key=lambda q: q["date"], reverse=True)
    queue.sort(key=lambda q: -q["priority"])
    return queue


class ReviewAction(BaseModel):
    action: str  # confirm | reject | adjust
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None


@router.post("/review/{detection_id}")
def review_detection(detection_id: int, body: ReviewAction) -> dict:
    if body.action not in ("confirm", "reject", "adjust"):
        raise HTTPException(422, "action must be confirm | reject | adjust")
    if body.action == "adjust" and None in (body.x, body.y, body.w, body.h):
        raise HTTPException(422, "adjust requires x, y, w, h")
    with session() as s:
        det = s.get(Detection, detection_id)
        if det is None:
            raise HTTPException(404, "no such detection")
        det.status = {"confirm": "confirmed", "reject": "rejected", "adjust": "adjusted"}[
            body.action
        ]
        s.add(det)
        s.add(
            Correction(
                detection_id=detection_id,
                action=body.action,
                x=body.x,
                y=body.y,
                w=body.w,
                h=body.h,
            )
        )
        s.commit()
        return {"detection_id": detection_id, "status": det.status}


# ------------------------------------------------------------------- market


@router.get("/market/prices")
def market_prices(start: date, end: date) -> dict:
    from app.tools.market import get_wti_prices

    return get_wti_prices(start, end)


@router.get("/market/eia")
def market_eia(start: date, end: date) -> dict:
    from app.tools.market import get_eia_cushing_stocks

    return get_eia_cushing_stocks(start, end)


@router.get("/market/correlation")
def market_correlation(farm_id: str = "cushing") -> dict:
    from app.tools.market import correlate_index_with_eia

    return correlate_index_with_eia(farm_id)


# --------------------------------------------------------------- validation

# The sweep is deterministic and pure numpy (~seconds); cached per process so
# the Validation page loads instantly after the first hit.
_SWEEP_CACHE: dict | None = None


@router.get("/validation/synthetic")
def validation_synthetic(refresh: bool = False) -> dict:
    from app.cv.validation import run_synthetic_sweep

    global _SWEEP_CACHE
    if _SWEEP_CACHE is None or refresh:
        _SWEEP_CACHE = run_synthetic_sweep()
    return _SWEEP_CACHE


@router.get("/validation/synthetic/case/{case_id}/image")
def validation_case_image(case_id: int, enhanced: bool = False):
    from fastapi.responses import Response

    from app.cv.validation import render_case_png

    try:
        return Response(render_case_png(case_id, enhanced=enhanced), media_type="image/png")
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/validation/eia")
def validation_eia(farm_id: str = "cushing") -> dict:
    from app.cv.validation import eia_comparison

    return eia_comparison(farm_id)


# ----------------------------------------------------------------- backtest


@router.get("/backtest")
def backtest(farm_id: str = "cushing") -> dict:
    from app.tools.backtest import backtest_index_signals

    return backtest_index_signals(farm_id)


# ------------------------------------------------------------------- export


@router.post("/export/labels")
def export_labels_route() -> dict:
    from app.tools.export import export_labels

    return export_labels()
