"""Bootstrap the tank registry from OpenStreetMap.

Tank locations are static infrastructure, and OSM maps them as
man_made=storage_tank polygons. We reduce each polygon to (centroid, radius)
since floating-roof tanks are circular. These become both the measurement
targets and the weak labels for detector training.
"""

import math

import httpx
from sqlmodel import select

from app.db.models import Farm, Tank
from app.db.session import session

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

MIN_RADIUS_M = 8.0  # ignore small product tanks — no measurable shadow at 10 m
MAX_RADIUS_M = 70.0


def _polygon_to_circle(geometry: list[dict]) -> tuple[float, float, float]:
    """(lon, lat, radius_m) from a closed way's lat/lon ring."""
    lats = [p["lat"] for p in geometry]
    lons = [p["lon"] for p in geometry]
    clat, clon = sum(lats) / len(lats), sum(lons) / len(lons)
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(clat))
    dists = [
        math.hypot((la - clat) * m_per_deg_lat, (lo - clon) * m_per_deg_lon)
        for la, lo in zip(lats, lons)
    ]
    return clon, clat, sum(dists) / len(dists)


def fetch_osm_tanks(farm: Farm) -> list[dict]:
    query = f"""
[out:json][timeout:90];
(
  way["man_made"="storage_tank"]({farm.lat_min},{farm.lon_min},{farm.lat_max},{farm.lon_max});
  way["building"="storage_tank"]({farm.lat_min},{farm.lon_min},{farm.lat_max},{farm.lon_max});
);
out geom;
"""
    resp = httpx.post(
        OVERPASS_URL,
        data={"data": query},
        timeout=120,
        # Overpass rejects anonymous clients with 406
        headers={"User-Agent": "oil-storage-intelligence/0.1 (portfolio project)"},
    )
    resp.raise_for_status()
    elements = resp.json().get("elements", [])
    tanks, seen = [], set()
    for el in elements:
        if el.get("type") != "way" or el["id"] in seen or not el.get("geometry"):
            continue
        seen.add(el["id"])
        lon, lat, radius = _polygon_to_circle(el["geometry"])
        if MIN_RADIUS_M <= radius <= MAX_RADIUS_M:
            tanks.append({"osm_id": el["id"], "lon": lon, "lat": lat, "radius_m": radius})
    return tanks


def bootstrap_tanks(farm_id: str) -> dict:
    """Upsert OSM tanks for a farm. Human/detector-sourced tanks are untouched."""
    with session() as s:
        farm = s.get(Farm, farm_id)
        if farm is None:
            raise ValueError(f"unknown farm: {farm_id}")
        existing = {
            t.osm_id: t
            for t in s.exec(
                select(Tank).where(Tank.farm_id == farm_id, Tank.source == "osm")
            ).all()
        }
        found = fetch_osm_tanks(farm)
        added = updated = 0
        for t in found:
            if t["osm_id"] in existing:
                row = existing[t["osm_id"]]
                row.lon, row.lat, row.radius_m = t["lon"], t["lat"], t["radius_m"]
                s.add(row)
                updated += 1
            else:
                s.add(Tank(farm_id=farm_id, source="osm", **t))
                added += 1
        s.commit()
    return {"farm": farm_id, "osm_tanks_found": len(found), "added": added, "updated": updated}
