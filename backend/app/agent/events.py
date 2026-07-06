"""Typed agent events: persisted for replay, fanned out live for SSE.

The subscribe-then-replay contract (see api/routes.py) means a client never
misses an event: it subscribes first, replays persisted rows, then drains the
live queue skipping already-seen sequence numbers.
"""

import asyncio
import json
from typing import Any

from app.db.models import Run, RunEvent, utcnow
from app.db.session import session


class EventBus:
    def __init__(self):
        self._subs: dict[str, list[asyncio.Queue]] = {}

    def subscribe(self, run_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.setdefault(run_id, []).append(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue) -> None:
        subs = self._subs.get(run_id, [])
        if q in subs:
            subs.remove(q)
        if not subs:
            self._subs.pop(run_id, None)

    def publish(self, run_id: str, event: dict) -> None:
        for q in self._subs.get(run_id, []):
            q.put_nowait(event)


BUS = EventBus()


class RunEmitter:
    """Sequenced emit for one run: persist to SQLite, then fan out."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.seq = 0

    def emit(self, type_: str, payload: dict[str, Any]) -> dict:
        self.seq += 1
        event = {
            "run_id": self.run_id,
            "seq": self.seq,
            "type": type_,
            "payload": payload,
            "ts": utcnow().isoformat(),
        }
        with session() as s:
            s.add(
                RunEvent(
                    run_id=self.run_id,
                    seq=self.seq,
                    type=type_,
                    payload=json.dumps(payload, default=str),
                )
            )
            s.commit()
        BUS.publish(self.run_id, event)
        return event

    def finish(
        self,
        status: str,
        report_md: str | None = None,
        verdict: str | None = None,
        cross_verdict: str | None = None,
    ) -> None:
        with session() as s:
            run = s.get(Run, self.run_id)
            if run:
                run.status = status
                run.finished_at = utcnow()
                run.report_md = report_md
                run.verdict = verdict
                run.cross_verdict = cross_verdict
                s.add(run)
                s.commit()
        self.emit("status", {"state": status})
