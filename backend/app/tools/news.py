"""News search via the GDELT DOC 2.0 API — free, keyless, full-text news index.
The agent uses this to hunt for real-world explanations of inventory anomalies."""

import time
from datetime import date, timedelta

import httpx

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
HEADERS = {"User-Agent": "oil-storage-intelligence/0.1 (portfolio project)"}


def search_news(query: str, start: date, end: date, max_records: int = 8) -> dict:
    params = {
        "query": f"{query} sourcelang:english",
        "mode": "artlist",
        "format": "json",
        "maxrecords": max_records,
        "sort": "hybridrel",
        "startdatetime": start.strftime("%Y%m%d") + "000000",
        # GDELT end is exclusive-ish on the day; pad one day.
        "enddatetime": (end + timedelta(days=1)).strftime("%Y%m%d") + "000000",
    }
    resp = httpx.get(GDELT_URL, params=params, timeout=30, headers=HEADERS)
    if resp.status_code == 429:
        # GDELT throttles per-IP at ~1 req/5s; one polite retry.
        time.sleep(8)
        resp = httpx.get(GDELT_URL, params=params, timeout=30, headers=HEADERS)
    if resp.status_code == 429:
        # Message is written for the planner LLM, which reads tool failures.
        raise RuntimeError(
            "GDELT is rate-limiting this network (shared-IP throttle). News is "
            "temporarily unavailable — proceed with price/EIA evidence instead."
        )
    resp.raise_for_status()
    try:
        articles = resp.json().get("articles", [])
    except ValueError:
        # GDELT returns plain-text errors with status 200
        raise RuntimeError(f"GDELT error: {resp.text[:200]}")
    return {
        "query": query,
        "window": f"{start.isoformat()}..{end.isoformat()}",
        "articles": [
            {
                "title": a.get("title", ""),
                "domain": a.get("domain", ""),
                "date": a.get("seendate", "")[:8],
                "url": a.get("url", ""),
            }
            for a in articles
        ],
    }
