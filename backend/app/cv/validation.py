"""Validation mode: how good are the measurements, checked two independent ways.

There is no public per-tank fill ground truth, so accuracy is established by:

1. Synthetic sweep — the forward renderer (synthetic.py) draws tanks with
   exactly known fullness across sun elevation, tank size and sensor noise;
   the estimator must recover them. This yields real MAE/bias numbers, checks
   that the reported sigma has honest coverage (a +/-1-sigma interval should
   catch ~2/3 of errors), verifies the refusal logic fires exactly where the
   physics says the signal is gone, and answers the enhancement question
   (does unsharp masking help or just look prettier) with paired evidence.

2. EIA comparison — the farm aggregate against the EIA's published weekly
   Cushing inventory: Pearson correlation plus week-over-week directional
   agreement. The index is relative by design, so direction and correlation
   are the claims being validated, never absolute barrels.

Every number here is inspectable in the UI (/validation) — accuracy is a
measured property, not a claim in a README.
"""

import io
import itertools
import math
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
from PIL import Image

from app.cv.enhance import unsharp
from app.cv.shadow_fill import (
    RES_M,
    SENSITIVITY_GATE_PX,
    empty_freeboard,
    measure_tank,
)
from app.cv.synthetic import freeboard_for_fullness, render_tank

# The sweep grid. Elevations straddle the refusal boundary on purpose: at a
# 12 m shell, l_empty_px drops below the 0.7 px sensitivity gate near ~57 deg,
# so 55/65 test that the estimator refuses rather than guesses.
SWEEP_FULLNESS = [round(0.05 + 0.1 * i, 2) for i in range(10)]  # 0.05 .. 0.95
SWEEP_ELEVATION = [15.0, 25.0, 35.0, 45.0, 55.0, 65.0]
SWEEP_RADIUS_PX = [3.0, 5.0, 8.0]  # 30 / 50 / 80 m tanks
SWEEP_NOISE = [0.0, 40.0, 80.0]  # sensor-noise DN on a ~1500-2600 DN scale
SWEEP_AZIMUTH = 155.0
SWEEP_SHELL_M = 12.0
_CASE_SEED = 1000  # + case_id -> deterministic noise per case


@lru_cache(maxsize=1)
def _case_params() -> list[dict]:
    grid = itertools.product(SWEEP_FULLNESS, SWEEP_ELEVATION, SWEEP_RADIUS_PX, SWEEP_NOISE)
    return [
        {
            "case_id": i,
            "fullness_true": f,
            "sun_elevation": e,
            "radius_px": r,
            "noise_sigma": n,
        }
        for i, (f, e, r, n) in enumerate(grid)
    ]


def _render_case(p: dict) -> tuple[np.ndarray, float, float]:
    """Deterministic render for a sweep case -> (image, cx, cy)."""
    size = 64 if p["radius_px"] > 6 else 48
    c = size / 2.0
    img = render_tank(
        size,
        c,
        c,
        p["radius_px"],
        SWEEP_AZIMUTH,
        p["sun_elevation"],
        freeboard_for_fullness(p["fullness_true"], SWEEP_SHELL_M),
        noise_sigma=p["noise_sigma"],
        rng=np.random.default_rng(_CASE_SEED + p["case_id"]),
    )
    return img, c, c


def _physics_expects_refusal(sun_elevation: float) -> bool:
    """Where the estimator's sensitivity gate must fire, computed from the
    same named policy constants it uses — retuning the gate in shadow_fill
    automatically moves this expectation with it."""
    l_empty_px = (empty_freeboard(SWEEP_SHELL_M) / math.tan(math.radians(sun_elevation))) / RES_M
    return l_empty_px < SENSITIVITY_GATE_PX


def _pack(m, fullness_true: float) -> dict:
    refused = m.fullness is None
    return {
        "fullness": m.fullness,
        "error": round(m.fullness - fullness_true, 3) if not refused else None,
        "sigma": m.fullness_sigma,
        "quality": m.quality,
        "issues": m.issues,
        "refused": refused,
    }


def _variant_stats(cases: list[dict], key: str) -> dict:
    measured = [c for c in cases if not c[key]["refused"]]
    stats: dict = {
        "n_cases": len(cases),
        "n_measured": len(measured),
        "refusal_rate": round(1 - len(measured) / len(cases), 3) if cases else None,
    }
    # Refusal alignment: does the estimator refuse exactly where physics says
    # there is nothing to measure?
    aligned = [c for c in cases if c[key]["refused"] == c["physics_expects_refusal"]]
    stats["refusal_alignment"] = round(len(aligned) / len(cases), 3) if cases else None
    if measured:
        err = np.array([c[key]["error"] for c in measured], dtype=float)
        stats["mae"] = round(float(np.mean(np.abs(err))), 4)
        stats["bias"] = round(float(np.mean(err)), 4)
        stats["rmse"] = round(float(np.sqrt(np.mean(err**2))), 4)
        sig = np.array(
            [c[key]["sigma"] if c[key]["sigma"] else np.nan for c in measured], dtype=float
        )
        ok = ~np.isnan(sig)
        if ok.any():
            stats["sigma_coverage_1s"] = round(float(np.mean(np.abs(err[ok]) <= sig[ok])), 3)
            stats["sigma_coverage_2s"] = round(float(np.mean(np.abs(err[ok]) <= 2 * sig[ok])), 3)
        by_elev = {}
        for e in SWEEP_ELEVATION:
            sub = [c for c in cases if c["sun_elevation"] == e]
            sub_m = [c for c in sub if not c[key]["refused"]]
            by_elev[str(e)] = {
                "n": len(sub),
                "refusal_rate": round(1 - len(sub_m) / len(sub), 3) if sub else None,
                "mae": (
                    round(float(np.mean([abs(c[key]["error"]) for c in sub_m])), 4)
                    if sub_m
                    else None
                ),
            }
        stats["by_elevation"] = by_elev
    return stats


def _enhancement_verdict(cases: list[dict]) -> dict:
    """Paired comparison on cases both variants measured — the evidence that
    answers whether enhancement adds information or just contrast."""
    paired = [c for c in cases if not c["base"]["refused"] and not c["enhanced"]["refused"]]
    out: dict = {"n_paired": len(paired)}
    if paired:
        base = np.array([abs(c["base"]["error"]) for c in paired])
        enh = np.array([abs(c["enhanced"]["error"]) for c in paired])
        delta = float(np.mean(enh) - np.mean(base))  # negative = enhancement helps
        out["mae_base"] = round(float(np.mean(base)), 4)
        out["mae_enhanced"] = round(float(np.mean(enh)), 4)
        out["mae_delta"] = round(delta, 4)
        out["enhanced_better_frac"] = round(float(np.mean(enh < base)), 3)
        if abs(delta) < 0.01:
            out["verdict"] = (
                "no material difference — sharpening redistributes contrast the "
                "sensor already recorded; it does not add information at 10 m/px"
            )
        elif delta < 0:
            out["verdict"] = f"enhancement reduces MAE by {abs(delta):.3f} on synthetic ground truth"
        else:
            out["verdict"] = (
                f"enhancement INCREASES MAE by {delta:.3f} — amplified noise/texture "
                "crosses the unmixing noise floor; prettier is not more accurate"
            )
    out["refusals_base"] = int(sum(1 for c in cases if c["base"]["refused"]))
    out["refusals_enhanced"] = int(sum(1 for c in cases if c["enhanced"]["refused"]))
    return out


def run_synthetic_sweep() -> dict:
    """Run the full grid twice (baseline and enhanced). ~1000 small-window
    measurements; a few seconds of numpy."""
    cases = []
    for p in _case_params():
        img, cx, cy = _render_case(p)
        base = measure_tank(
            img, None, cx, cy, p["radius_px"], SWEEP_AZIMUTH, p["sun_elevation"], SWEEP_SHELL_M
        )
        enh = measure_tank(
            unsharp(img), None, cx, cy, p["radius_px"], SWEEP_AZIMUTH, p["sun_elevation"], SWEEP_SHELL_M
        )
        cases.append(
            {
                **p,
                "physics_expects_refusal": _physics_expects_refusal(p["sun_elevation"]),
                "base": _pack(base, p["fullness_true"]),
                "enhanced": _pack(enh, p["fullness_true"]),
            }
        )
    return {
        "grid": {
            "fullness": SWEEP_FULLNESS,
            "sun_elevation": SWEEP_ELEVATION,
            "radius_px": SWEEP_RADIUS_PX,
            "noise_sigma": SWEEP_NOISE,
            "azimuth": SWEEP_AZIMUTH,
            "shell_height_m": SWEEP_SHELL_M,
        },
        "summary": {
            "base": _variant_stats(cases, "base"),
            "enhanced": _variant_stats(cases, "enhanced"),
            "enhancement": _enhancement_verdict(cases),
        },
        "cases": cases,
    }


def render_case_png(case_id: int, enhanced: bool = False, scale: int = 8) -> bytes:
    """Reproduce one sweep case as a viewable PNG (nearest-neighbour upscale
    so the 10 m pixels stay honest — no interpolated smoothness)."""
    params = _case_params()
    if not 0 <= case_id < len(params):
        raise ValueError(f"case_id out of range 0..{len(params) - 1}")
    img, _, _ = _render_case(params[case_id])
    if enhanced:
        img = unsharp(img)
    lo, hi = float(img.min()), float(img.max())
    u8 = ((img - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    pil = Image.fromarray(u8, mode="L").resize(
        (u8.shape[1] * scale, u8.shape[0] * scale), Image.NEAREST
    )
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------- EIA overlay


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion — closed form, no scipy."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def eia_comparison(farm_id: str = "cushing") -> dict:
    """Aligned overlay of the satellite index vs EIA weekly Cushing stocks,
    with correlation and week-over-week directional agreement. Both series
    are z-scored for the overlay because the index is relative by design."""
    from app.cv.index import get_index_series
    from app.tools.market import get_eia_cushing_stocks

    if farm_id != "cushing":
        return {"farm": farm_id, "note": "EIA ground truth only exists for Cushing"}
    series = get_index_series(farm_id)
    if len(series) < 8:
        return {"farm": farm_id, "note": "need at least 8 index points to compare"}
    start = date.fromisoformat(series[0]["date"]) - timedelta(days=7)
    end = date.fromisoformat(series[-1]["date"]) + timedelta(days=7)
    eia = get_eia_cushing_stocks(start, end)

    eia_by_ord = {date.fromisoformat(p["date"]).toordinal(): p["kbbl"] for p in eia["points"]}
    pairs = []
    for p in series:
        o = date.fromisoformat(p["date"]).toordinal()
        near = [(abs(k - o), eia_by_ord[k]) for k in range(o - 4, o + 5) if k in eia_by_ord]
        if near:
            pairs.append({**p, "eia_kbbl": min(near)[1]})
    if len(pairs) < 8:
        return {"farm": farm_id, "note": "too few aligned index/EIA pairs"}

    ours = np.array([p["value"] for p in pairs])
    theirs = np.array([p["eia_kbbl"] for p in pairs])
    r = float(np.corrcoef(ours, theirs)[0, 1])

    d_ours, d_theirs = np.diff(ours), np.diff(theirs)
    moved = (d_ours != 0) & (d_theirs != 0)
    n_dir = int(moved.sum())
    hits = int((np.sign(d_ours[moved]) == np.sign(d_theirs[moved])).sum())
    wlo, whi = wilson_interval(hits, n_dir)

    zo = (ours - ours.mean()) / (ours.std() or 1e-9)
    zt = (theirs - theirs.mean()) / (theirs.std() or 1e-9)
    overlay = [
        {
            "date": p["date"],
            "index": p["value"],
            "index_ci_low": p["ci_low"],
            "index_ci_high": p["ci_high"],
            "eia_kbbl": p["eia_kbbl"],
            "index_z": round(float(zo[i]), 3),
            "eia_z": round(float(zt[i]), 3),
        }
        for i, p in enumerate(pairs)
    ]
    agreement = hits / n_dir if n_dir else None
    return {
        "farm": farm_id,
        "aligned_pairs": len(pairs),
        "pearson_r": round(r, 3),
        "direction_agreement": round(agreement, 3) if agreement is not None else None,
        "direction_n": n_dir,
        "direction_ci95": [round(wlo, 3), round(whi, 3)],
        "interpretation": (
            "directional agreement is statistically meaningful"
            if wlo > 0.5
            else "directional agreement is NOT distinguishable from chance at this sample size"
        ),
        "overlay": overlay,
    }
