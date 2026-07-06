"""Scene-level data-quality grading.

The estimator already refuses per tank (cloud, low sun, no signal); this
module rolls those refusals plus scene metadata up to one legible verdict —
good / degraded / unusable — with the reasons attached. The agent reads the
grade through inspect_scene and must weight evidence accordingly; the index
records why an unusable scene contributed nothing. Bad input should produce
a flagged gap, never a silently confident number.
"""

import numpy as np

from app.config import get_settings
from app.cv.index import MIN_QUALITY, MIN_TANKS  # single source: the index's own gate
from app.db.models import Measurement, Scene

CLOUD_DEGRADED = 0.10
LOW_USABLE_FRAC = 0.15
LOW_MEDIAN_QUALITY = 0.30
HIGH_MEDIAN_SIGMA = 0.35


def grade_scene(scene: Scene, measurements: list[Measurement]) -> dict:
    """Grade one scene from its metadata and per-tank measurements."""
    usable = [m for m in measurements if m.fullness is not None and m.quality > MIN_QUALITY]
    issue_counts: dict[str, int] = {}
    for m in measurements:
        for issue in filter(None, m.issues.split(",")):
            issue_counts[issue] = issue_counts.get(issue, 0) + 1

    cloud = scene.aoi_cloud_frac if scene.aoi_cloud_frac is not None else 0.0
    n = len(measurements)
    usable_frac = len(usable) / n if n else 0.0
    med_quality = float(np.median([m.quality for m in usable])) if usable else 0.0
    sigmas = [m.fullness_sigma for m in usable if m.fullness_sigma is not None]
    med_sigma = float(np.median(sigmas)) if sigmas else None

    hard, soft = [], []
    if n == 0:
        hard.append("unmeasured")
    if cloud > get_settings().max_aoi_cloud_frac:  # same bar as the ingest gate
        hard.append(f"aoi_cloud_frac_{cloud:.2f}")
    if n and len(usable) < MIN_TANKS:
        hard.append(f"too_few_usable_tanks({len(usable)}<{MIN_TANKS})")
    if not hard:
        if cloud > CLOUD_DEGRADED:
            soft.append("partial_cloud")
        if usable_frac < LOW_USABLE_FRAC:
            soft.append("low_usable_fraction")
        if med_quality < LOW_MEDIAN_QUALITY:
            soft.append("low_median_quality")
        if med_sigma is not None and med_sigma > HIGH_MEDIAN_SIGMA:
            soft.append("high_measurement_sigma")

    grade = "unusable" if hard else ("degraded" if soft else "good")
    return {
        "grade": grade,
        "reasons": hard or soft,
        "tanks_measured": n,
        "tanks_usable": len(usable),
        "usable_fraction": round(usable_frac, 3),
        "median_quality": round(med_quality, 3),
        "median_fullness_sigma": round(med_sigma, 3) if med_sigma is not None else None,
        "aoi_cloud_frac": round(cloud, 3),
        "issue_counts": issue_counts,
    }
