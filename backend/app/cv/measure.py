"""Per-scene measurement pass: project registered tanks onto the chip, run the
shadow-fill estimator, persist Measurement rows, and maintain the Detection
rows that feed the human review queue."""

import numpy as np
from sqlmodel import delete, select

from app.cv.shadow_fill import RES_M, measure_tank
from app.db.models import Detection, Measurement, Scene, Tank
from app.db.session import session
from app.ingest.cog import SCL_BAD
from app.ingest.pipeline import load_chip_arrays, lonlat_to_px


def _visible_tanks(s, scene: Scene) -> list[tuple[Tank, float, float, float]]:
    """(tank, cx, cy, r_px) for active tanks fully inside the chip."""
    tanks = s.exec(
        select(Tank).where(Tank.farm_id == scene.farm_id, Tank.active == True)  # noqa: E712
    ).all()
    out = []
    for t in tanks:
        cx, cy = lonlat_to_px(scene, t.lon, t.lat)
        r_px = t.radius_m / RES_M
        if 2 * r_px <= cx <= scene.width - 2 * r_px and 2 * r_px <= cy <= scene.height - 2 * r_px:
            out.append((t, cx, cy, r_px))
    return out


def measure_scene(scene_id: int) -> dict:
    """Idempotent: wipes and rewrites measurements for the scene."""
    with session() as s:
        scene = s.get(Scene, scene_id)
        if scene is None:
            raise ValueError(f"unknown scene: {scene_id}")
        arrays = load_chip_arrays(scene)
        brightness = np.mean(
            [arrays[b].astype(np.float32) for b in ("red", "green", "blue", "nir")],
            axis=0,
        )
        scl_bad = np.isin(arrays["scl"], SCL_BAD)

        targets = _visible_tanks(s, scene)
        shell_height = _shell_height(s, scene.farm_id)
        s.exec(delete(Measurement).where(Measurement.scene_id == scene_id))
        # Refresh machine-made detections to match the current estimator, but
        # never touch ones a human has reviewed — corrections are ground truth.
        existing = s.exec(select(Detection).where(Detection.scene_id == scene_id)).all()
        reviewed_tanks = {
            d.tank_id for d in existing if d.status in ("confirmed", "rejected", "adjusted")
        }
        for d in existing:
            if d.status in ("auto", "flagged"):
                s.delete(d)

        measured = usable = flagged = 0
        for tank, cx, cy, r_px in targets:
            m = measure_tank(
                brightness,
                scl_bad,
                cx,
                cy,
                r_px,
                scene.sun_azimuth,
                scene.sun_elevation,
                shell_height,
            )
            s.add(
                Measurement(
                    scene_id=scene_id,
                    tank_id=tank.id,
                    crescent_px=m.crescent_px,
                    shadow_depth_m=m.shadow_depth_m,
                    freeboard_m=m.freeboard_m,
                    fullness=m.fullness,
                    fullness_sigma=m.fullness_sigma,
                    quality=m.quality,
                    issues=",".join(m.issues),
                )
            )
            measured += 1
            if m.fullness is not None and m.quality > 0.15:
                usable += 1
            if tank.id not in reviewed_tanks:
                # Geometry-suspect tanks land in the review queue automatically.
                # (shadow_overflow is a saturation condition, not a box problem
                # — it degrades quality but is not worth a human's time.)
                suspicious = "geometry_mismatch" in m.issues
                s.add(
                    Detection(
                        scene_id=scene_id,
                        tank_id=tank.id,
                        x=cx - r_px,
                        y=cy - r_px,
                        w=2 * r_px,
                        h=2 * r_px,
                        confidence=1.0,
                        source="osm_projection",
                        status="flagged" if suspicious else "auto",
                        flag_reason=",".join(m.issues) if suspicious else None,
                    )
                )
                if suspicious:
                    flagged += 1
        s.commit()
    return {
        "scene_id": scene_id,
        "tanks_measured": measured,
        "usable_measurements": usable,
        "auto_flagged": flagged,
    }


def _shell_height(s, farm_id: str) -> float:
    from app.db.models import Farm

    farm = s.get(Farm, farm_id)
    return farm.shell_height_m if farm else 12.0


def measure_scene_ab(scene_id: int) -> dict:
    """Side-by-side A/B: every visible tank measured on the raw brightness and
    on an unsharp-enhanced copy, nothing persisted. Real chips have no ground
    truth, so this shows WHAT changes; whether enhancement is actually more
    accurate is answered by the synthetic sweep (cv/validation.py), which has
    exact ground truth."""
    from app.cv.enhance import unsharp

    with session() as s:
        scene = s.get(Scene, scene_id)
        if scene is None:
            raise ValueError(f"unknown scene: {scene_id}")
        arrays = load_chip_arrays(scene)
        targets = _visible_tanks(s, scene)
        shell = _shell_height(s, scene.farm_id)
    brightness = np.mean(
        [arrays[b].astype(np.float32) for b in ("red", "green", "blue", "nir")],
        axis=0,
    )
    scl_bad = np.isin(arrays["scl"], SCL_BAD)
    enhanced = unsharp(brightness)

    def _pack(m) -> dict:
        return {
            "fullness": m.fullness,
            "sigma": m.fullness_sigma,
            "quality": m.quality,
            "issues": ",".join(m.issues),
        }

    tanks, deltas = [], []
    usable_a = usable_b = 0
    for tank, cx, cy, r_px in targets:
        args = (cx, cy, r_px, scene.sun_azimuth, scene.sun_elevation, shell)
        a = measure_tank(brightness, scl_bad, *args)
        b = measure_tank(enhanced, scl_bad, *args)
        usable_a += a.fullness is not None and a.quality > 0.15
        usable_b += b.fullness is not None and b.quality > 0.15
        delta = (
            round(b.fullness - a.fullness, 3)
            if a.fullness is not None and b.fullness is not None
            else None
        )
        if delta is not None:
            deltas.append(delta)
        tanks.append(
            {
                "tank_id": tank.id,
                "x": cx - r_px,
                "y": cy - r_px,
                "w": 2 * r_px,
                "h": 2 * r_px,
                "base": _pack(a),
                "enhanced": _pack(b),
                "delta_fullness": delta,
            }
        )
    return {
        "scene_id": scene_id,
        "summary": {
            "tanks": len(tanks),
            "usable_base": int(usable_a),
            "usable_enhanced": int(usable_b),
            "n_both_measured": len(deltas),
            "mean_abs_delta_fullness": (
                round(float(np.mean(np.abs(deltas))), 4) if deltas else None
            ),
            "note": "no per-tank ground truth exists on real chips — see "
            "/api/validation/synthetic for which variant is more accurate",
        },
        "tanks": tanks,
    }


def measure_all_unmeasured(farm_id: str, force: bool = False) -> dict:
    """Incremental by default (the agent's path); force=True re-measures every
    scene, e.g. after an estimator change."""
    with session() as s:
        scene_ids = s.exec(select(Scene.id).where(Scene.farm_id == farm_id)).all()
        measured = set(s.exec(select(Measurement.scene_id).distinct()).all())
    todo = scene_ids if force else [sid for sid in scene_ids if sid not in measured]
    results = [measure_scene(sid) for sid in todo]
    return {
        "farm": farm_id,
        "scenes_processed": len(results),
        "usable_measurements": sum(r["usable_measurements"] for r in results),
    }
