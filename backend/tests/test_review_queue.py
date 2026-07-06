"""Review queue prioritization: the human's first click must land on the
detection whose correction teaches the model the most — flagged geometry
problems first, then the least-confident measurements, never just newest."""

from datetime import date

from app.api.routes import review_queue
from app.db.models import Detection, Measurement, Scene, Tank
from app.db.session import session


def _seed():
    with session() as s:
        scene = Scene(
            farm_id="cushing",
            stac_id="QTEST",
            captured_on=date(2026, 6, 1),
            cloud_cover=1.0,
            aoi_cloud_frac=0.0,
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
        s.add(scene)
        s.commit()
        tanks = [Tank(farm_id="cushing", lon=0, lat=0, radius_m=25.0) for _ in range(3)]
        for t in tanks:
            s.add(t)
        s.commit()
        specs = [
            # (status, quality, issues) — priorities must come out in this order
            ("flagged", 0.02, "geometry_mismatch"),
            ("auto", 0.05, ""),
            ("auto", 0.9, ""),
        ]
        ids = []
        for tank, (status, quality, issues) in zip(tanks, specs):
            d = Detection(
                scene_id=scene.id,
                tank_id=tank.id,
                x=1,
                y=1,
                w=5,
                h=5,
                confidence=1.0,
                source="osm_projection",
                status=status,
                flag_reason=issues or None,
            )
            s.add(d)
            s.add(
                Measurement(
                    scene_id=scene.id,
                    tank_id=tank.id,
                    crescent_px=3.0,
                    fullness=0.5,
                    fullness_sigma=0.2,
                    quality=quality,
                    issues=issues,
                )
            )
            s.commit()
            ids.append(d.id)
    return ids


def test_least_confident_first(fresh_env):
    ids = _seed()
    queue = review_queue()
    assert [q["detection_id"] for q in queue[:3]] == ids
    assert queue[0]["status"] == "flagged"
    assert "flagged" in queue[0]["priority_reasons"]
    assert "geometry_mismatch" in queue[0]["priority_reasons"]
    priorities = [q["priority"] for q in queue]
    assert priorities == sorted(priorities, reverse=True)
    assert queue[0]["measurement"]["quality"] == 0.02


def test_limit_respected(fresh_env):
    _seed()
    assert len(review_queue(limit=1)) == 1


def test_flagged_only_mode(fresh_env):
    ids = _seed()
    queue = review_queue(include_low_confidence=False)
    assert [q["detection_id"] for q in queue] == [ids[0]]
