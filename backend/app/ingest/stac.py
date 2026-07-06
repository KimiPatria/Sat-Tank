"""Sentinel-2 L2A scene discovery via the Element84 Earth Search STAC API.

No auth required. We search per farm AOI, filter by cloud cover, and pick the
clearest acquisition per ISO week so the time series has a roughly even cadence
without hammering the API.
"""

from dataclasses import dataclass
from datetime import date, datetime

import httpx

from app.config import get_settings


@dataclass
class SceneCandidate:
    stac_id: str
    captured_on: date
    cloud_cover: float
    sun_elevation: float
    sun_azimuth: float
    epsg: int
    boa_offset_applied: bool
    assets: dict[str, str]  # band name -> COG href


_BANDS = ("red", "green", "blue", "nir", "scl")


def _item_to_candidate(item: dict) -> SceneCandidate | None:
    props = item.get("properties", {})
    assets = item.get("assets", {})
    hrefs = {b: assets[b]["href"] for b in _BANDS if b in assets}
    if len(hrefs) != len(_BANDS):
        return None
    epsg = props.get("proj:epsg")
    if epsg is None:  # newer STAC versions moved this into proj:code
        code = props.get("proj:code", "")
        if code.startswith("EPSG:"):
            epsg = int(code.split(":")[1])
    if epsg is None or props.get("view:sun_elevation") is None:
        return None
    return SceneCandidate(
        stac_id=item["id"],
        captured_on=datetime.fromisoformat(
            props["datetime"].replace("Z", "+00:00")
        ).date(),
        cloud_cover=float(props.get("eo:cloud_cover", 100.0)),
        sun_elevation=float(props["view:sun_elevation"]),
        sun_azimuth=float(props["view:sun_azimuth"]),
        epsg=int(epsg),
        boa_offset_applied=bool(props.get("earthsearch:boa_offset_applied", False)),
        assets=hrefs,
    )


def _covers_aoi(item: dict, bbox: tuple[float, float, float, float]) -> bool:
    """Require the granule to fully contain the AOI so chips are never partial."""
    ib = item.get("bbox")
    if not ib or len(ib) < 4:
        return False
    return ib[0] <= bbox[0] and ib[1] <= bbox[1] and ib[2] >= bbox[2] and ib[3] >= bbox[3]


def search_scenes(
    bbox: tuple[float, float, float, float],
    start: date,
    end: date,
    max_cloud: float | None = None,
) -> list[SceneCandidate]:
    settings = get_settings()
    if max_cloud is None:
        max_cloud = settings.max_scene_cloud_cover
    body = {
        "collections": [settings.stac_collection],
        "bbox": list(bbox),
        "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "limit": 200,
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
    }
    url = f"{settings.stac_api_url}/search"
    candidates: list[SceneCandidate] = []
    with httpx.Client(timeout=60) as client:
        while True:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            page = resp.json()
            for item in page.get("features", []):
                if not _covers_aoi(item, bbox):
                    continue
                cand = _item_to_candidate(item)
                if cand:
                    candidates.append(cand)
            next_link = next(
                (l for l in page.get("links", []) if l.get("rel") == "next"), None
            )
            if not next_link:
                break
            body = next_link.get("body", body)
            url = next_link.get("href", url)
    return candidates


def best_per_week(candidates: list[SceneCandidate]) -> list[SceneCandidate]:
    """Clearest scene per ISO week — even cadence, minimal downloads."""
    by_week: dict[tuple[int, int], SceneCandidate] = {}
    for cand in candidates:
        key = cand.captured_on.isocalendar()[:2]
        if key not in by_week or cand.cloud_cover < by_week[key].cloud_cover:
            by_week[key] = cand
    return sorted(by_week.values(), key=lambda c: c.captured_on)
