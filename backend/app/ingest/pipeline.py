"""Ingest pipeline: STAC search -> windowed COG read -> chip files + Scene rows.

Used by both the offline CLI (bulk backfill) and the agent's fetch_imagery tool
(small incremental fetches, budget-capped).
"""

from datetime import date

import numpy as np
from PIL import Image
from sqlmodel import select

from app.config import get_settings
from app.db.models import Farm, Scene
from app.db.session import session
from app.ingest.cog import Chip, read_chip
from app.ingest.stac import SceneCandidate, best_per_week, search_scenes


def farm_bbox(farm: Farm) -> tuple[float, float, float, float]:
    return (farm.lon_min, farm.lat_min, farm.lon_max, farm.lat_max)


def _save_chip(chip: Chip, farm_id: str, cand: SceneCandidate) -> tuple[str, str]:
    settings = get_settings()
    out_dir = settings.chips_dir / farm_id
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cand.captured_on.isoformat()}_{cand.stac_id}"
    png_path = out_dir / f"{stem}.png"
    npz_path = out_dir / f"{stem}.npz"
    Image.fromarray(chip.rgb_u8()).save(png_path)
    np.savez_compressed(npz_path, scl=chip.scl, **chip.bands)
    rel = lambda p: str(p.relative_to(settings.data_dir))
    return rel(png_path), rel(npz_path)


def load_chip_arrays(scene: Scene) -> dict[str, np.ndarray]:
    settings = get_settings()
    with np.load(settings.data_dir / scene.chip_npz) as z:
        return {k: z[k] for k in z.files}


def lonlat_to_px(scene: Scene, lon: float, lat: float) -> tuple[float, float]:
    """Map WGS84 -> chip pixel (col, row) via the scene's UTM bounds, 10 m grid."""
    from rasterio.warp import transform as warp_transform

    xs, ys = warp_transform("EPSG:4326", f"EPSG:{scene.epsg}", [lon], [lat])
    col = (xs[0] - scene.utm_minx) / 10.0
    row = (scene.utm_maxy - ys[0]) / 10.0
    return col, row


def ingest_farm(
    farm_id: str,
    start: date,
    end: date,
    max_new_scenes: int | None = None,
    on_progress=None,
) -> dict:
    """Fetch clearest-per-week scenes for a farm. Idempotent: skips known STAC ids.

    Returns a summary dict (also used as the agent tool result).
    """
    settings = get_settings()
    with session() as s:
        farm = s.get(Farm, farm_id)
        if farm is None:
            raise ValueError(f"unknown farm: {farm_id}")
        known = set(
            s.exec(select(Scene.stac_id).where(Scene.farm_id == farm_id)).all()
        )

    bbox = farm_bbox(farm)
    weekly = best_per_week(search_scenes(bbox, start, end))
    new = [c for c in weekly if c.stac_id not in known]
    n_known = len(weekly) - len(new)
    n_deferred = 0
    if max_new_scenes is not None and len(new) > max_new_scenes:
        n_deferred = len(new) - max_new_scenes
        new = new[:max_new_scenes]

    added, skipped_cloudy, errors = [], [], []
    for cand in new:
        try:
            chip = read_chip(cand, bbox)
        except Exception as e:  # noqa: BLE001 — network reads fail; keep ingesting
            errors.append(f"{cand.stac_id}: {type(e).__name__}: {e}")
            continue
        if chip.bad_frac > settings.max_aoi_cloud_frac:
            skipped_cloudy.append(cand.captured_on.isoformat())
            continue
        png_rel, npz_rel = _save_chip(chip, farm_id, cand)
        h, w = chip.shape
        with session() as s:
            s.add(
                Scene(
                    farm_id=farm_id,
                    stac_id=cand.stac_id,
                    captured_on=cand.captured_on,
                    cloud_cover=cand.cloud_cover,
                    aoi_cloud_frac=chip.bad_frac,
                    sun_elevation=cand.sun_elevation,
                    sun_azimuth=cand.sun_azimuth,
                    epsg=cand.epsg,
                    utm_minx=chip.utm_bounds[0],
                    utm_miny=chip.utm_bounds[1],
                    utm_maxx=chip.utm_bounds[2],
                    utm_maxy=chip.utm_bounds[3],
                    width=w,
                    height=h,
                    chip_png=png_rel,
                    chip_npz=npz_rel,
                )
            )
            s.commit()
        added.append(cand.captured_on.isoformat())
        if on_progress:
            on_progress(cand.captured_on.isoformat())

    return {
        "farm": farm_id,
        "searched_weeks": len(weekly),
        "already_ingested": n_known,
        "deferred_by_budget": n_deferred,
        "added": added,
        "skipped_cloudy_aoi": skipped_cloudy,
        "errors": errors[:5],
    }
