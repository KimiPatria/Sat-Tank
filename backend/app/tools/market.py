"""Market data: WTI spot prices (FRED, keyless) and EIA weekly Cushing stocks
(free API key). EIA is the ground truth our index is validated against."""

import csv
import io
from datetime import date

import httpx

from app.config import get_settings

# DCOILWTICO = WTI spot price, Cushing OK — the exact hub we watch. The
# fredgraph.csv endpoint is public and keyless.
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
EIA_URL = "https://api.eia.gov/v2/petroleum/stoc/wstk/data/"
EIA_CUSHING_SERIES = "W_EPC0_SAX_YCUOK_MBBL"  # weekly Cushing OK crude stocks, kbbl


def get_wti_prices(start: date, end: date) -> dict:
    """Daily WTI spot (Cushing) from FRED's public CSV endpoint."""
    params = {"id": "DCOILWTICO", "cosd": start.isoformat(), "coed": end.isoformat()}
    resp = httpx.get(FRED_URL, params=params, timeout=30, follow_redirects=True)
    resp.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(resp.text)))
    series = [
        {"date": r["observation_date"], "close": float(r["DCOILWTICO"])}
        for r in rows
        if r.get("DCOILWTICO", ".") not in (".", "", None)
    ]
    if not series:
        raise RuntimeError(f"FRED returned no WTI data: {resp.text[:120]!r}")
    closes = [p["close"] for p in series]
    return {
        "symbol": "WTI spot, Cushing (FRED DCOILWTICO)",
        "points": series,
        "start_close": closes[0],
        "end_close": closes[-1],
        "pct_change": round((closes[-1] / closes[0] - 1) * 100, 2),
        "min": min(closes),
        "max": max(closes),
    }


def get_eia_cushing_stocks(start: date, end: date) -> dict:
    """Weekly Cushing crude inventory (thousand barrels) from the EIA v2 API."""
    key = get_settings().eia_api_key
    if not key:
        raise RuntimeError("EIA_API_KEY not set — register free at eia.gov/opendata")
    params = {
        "api_key": key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": EIA_CUSHING_SERIES,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
    }
    resp = httpx.get(EIA_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json().get("response", {}).get("data", [])
    points = [
        {"date": d["period"], "kbbl": float(d["value"])}
        for d in data
        if d.get("value") is not None
    ]
    if not points:
        raise RuntimeError("EIA returned no data for the requested range")
    return {
        "series": "Cushing, OK crude oil stocks (EIA weekly)",
        "unit": "thousand barrels",
        "points": points,
        "latest": points[-1],
        "change_over_range_kbbl": round(points[-1]["kbbl"] - points[0]["kbbl"], 1),
    }


def correlate_index_with_eia(farm_id: str) -> dict:
    """Pearson r between our satellite index and EIA ground truth (Cushing only).
    This is the calibration/credibility number for the whole approach."""
    from app.cv.index import get_index_series

    series = get_index_series(farm_id)
    if farm_id != "cushing":
        return {"farm": farm_id, "note": "EIA ground truth only exists for Cushing"}
    if len(series) < 8:
        return {"farm": farm_id, "note": "need at least 8 index points to correlate"}
    start = date.fromisoformat(series[0]["date"])
    end = date.fromisoformat(series[-1]["date"])
    eia = get_eia_cushing_stocks(start, end)

    # Align each index point to the nearest EIA week within 4 days.
    eia_by_date = {date.fromisoformat(p["date"]).toordinal(): p["kbbl"] for p in eia["points"]}
    pairs = []
    for p in series:
        o = date.fromisoformat(p["date"]).toordinal()
        near = [eia_by_date[k] for k in range(o - 4, o + 5) if k in eia_by_date]
        if near:
            pairs.append((p["value"], near[0]))
    if len(pairs) < 8:
        return {"farm": farm_id, "note": "too few aligned index/EIA pairs"}

    import numpy as np

    ours, theirs = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    r = float(np.corrcoef(ours, theirs)[0, 1])
    return {
        "farm": farm_id,
        "aligned_pairs": len(pairs),
        "pearson_r": round(r, 3),
        "interpretation": (
            "index tracks EIA ground truth" if r > 0.4 else
            "weak agreement — treat index direction with caution" if r > 0.1 else
            "no agreement with ground truth — index unreliable for this range"
        ),
    }
