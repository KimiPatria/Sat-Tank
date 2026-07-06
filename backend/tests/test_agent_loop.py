"""Agent loop behaviour with a scripted fake LLM: correct event sequence,
budget enforcement, unknown-tool handling, and report persistence — no
network, no real providers."""

import json

import pytest
from sqlmodel import select

from app.llm.router import LLMResponse, Role


class FakeRouter:
    """Pops scripted planner decisions; other roles return canned text.
    The verifier is scripted separately so both concur and dissent paths
    are testable, and runs as provider "fake2" so it counts as independent."""

    def __init__(self, planner_decisions: list[dict], verifier: dict | None = None):
        self.planner_decisions = list(planner_decisions)
        self.verifier = verifier or {"own_conclusion": "same", "verdict": "concur", "disagreements": []}
        self.usage = {"fake": {"calls": 0, "input_tokens": 0, "output_tokens": 0}}
        self.verifier_prefer: str | None = None
        self.synth_calls = 0

    async def complete(self, role, system, user, json_mode=False, temperature=0.2, prefer_provider=None):
        self.usage["fake"]["calls"] += 1
        if role == Role.PLANNER:
            decision = (
                self.planner_decisions.pop(0)
                if self.planner_decisions
                else {"thought": "done", "action": "conclude"}
            )
            return LLMResponse(text=json.dumps(decision), provider="fake", model="planner")
        if role == Role.ANALYST:
            return LLMResponse(text="Condensed evidence note.", provider="fake", model="analyst")
        if role == Role.SYNTHESIZER:
            self.synth_calls += 1
            return LLMResponse(
                text="## TL;DR\nAll quiet. [E1]", provider="fake", model="synth"
            )
        if role == Role.VERIFIER:
            self.verifier_prefer = prefer_provider
            return LLMResponse(
                text=json.dumps(self.verifier), provider="fake2", model="verifier"
            )
        return LLMResponse(
            text=json.dumps({"verdict": "pass", "issues": []}), provider="fake", model="critic"
        )


async def _run(monkeypatch, decisions, verifier=None):
    import app.agent.orchestrator as orch
    from app.db.models import Run
    from app.db.session import session

    fake = FakeRouter(decisions, verifier=verifier)
    monkeypatch.setattr(orch, "get_router", lambda: fake)
    with session() as s:
        run = Run(id="testrun1", farm_id="cushing", question="What is happening?")
        s.add(run)
        s.commit()
    await orch.run_investigation("testrun1")
    with session() as s:
        run = s.get(Run, "testrun1")
        from app.db.models import RunEvent

        events = s.exec(
            select(RunEvent).where(RunEvent.run_id == "testrun1").order_by(RunEvent.seq)
        ).all()
    return run, [(e.type, json.loads(e.payload)) for e in events], fake


async def test_happy_path_event_sequence(fresh_env, monkeypatch):
    run, events, _ = await _run(
        monkeypatch,
        [
            {
                "thought": "check the signal first",
                "action": "tool",
                "tool": "get_fullness_series",
                "args": {"farm_id": "cushing"},
            },
            {"thought": "enough evidence", "action": "conclude"},
        ],
    )
    assert run.status == "completed"
    assert run.verdict == "pass"
    assert run.cross_verdict == "concur"
    assert "TL;DR" in run.report_md
    types = [t for t, _ in events]
    # status → plan → tool_call → tool_result → observation → plan(conclude)
    # → report_draft → critique → cross_check → report → usage → status
    assert types[0] == "status"
    assert types[1] == "plan"
    assert "tool_call" in types and "tool_result" in types and "observation" in types
    assert types.index("critique") > types.index("report_draft")
    assert types.index("cross_check") > types.index("critique")
    assert types.index("report") > types.index("cross_check")
    assert types[-1] == "status" and events[-1][1]["state"] == "completed"
    # the tool actually ran against the (empty) test DB
    tool_result = next(p for t, p in events if t == "tool_result")
    assert tool_result["ok"] is True
    assert tool_result["result"]["n_points"] == 0


async def test_cross_check_dissent_triggers_reconciliation(fresh_env, monkeypatch):
    run, events, fake = await _run(
        monkeypatch,
        [{"thought": "done", "action": "conclude"}],
        verifier={
            "own_conclusion": "The trend is a build, not a draw.",
            "verdict": "dissent",
            "disagreements": ["draft says draw; evidence shows build"],
        },
    )
    assert run.status == "completed"
    assert run.cross_verdict == "dissent-reconciled"
    # the check must be routed away from the synthesizer's provider
    assert fake.verifier_prefer in ("groq", "gemini")
    cc = next(p for t, p in events if t == "cross_check")
    assert cc["verdict"] == "dissent"
    assert cc["independent"] is True
    assert cc["disagreements"]
    # dissent forces exactly one extra synthesis pass (the reconciliation)
    assert fake.synth_calls == 2
    drafts = [p for t, p in events if t == "report_draft"]
    assert drafts[-1]["cycle"] == "reconcile"


async def test_unknown_tool_becomes_evidence_not_crash(fresh_env, monkeypatch):
    run, events, _ = await _run(
        monkeypatch,
        [
            {"thought": "hm", "action": "tool", "tool": "does_not_exist", "args": {}},
            {"thought": "ok", "action": "conclude"},
        ],
    )
    assert run.status == "completed"
    obs = next(p for t, p in events if t == "observation")
    assert "unknown tool" in obs["note"]


async def test_news_budget_enforced(fresh_env, monkeypatch):
    from app.tools.registry import TOOLS_BY_NAME

    calls = {"n": 0}

    def fake_news(**kwargs):
        calls["n"] += 1
        return {"articles": []}

    monkeypatch.setattr(TOOLS_BY_NAME["search_news"], "fn", fake_news)
    ask = {
        "thought": "search",
        "action": "tool",
        "tool": "search_news",
        "args": {"query": "oil", "start_date": "2026-01-01", "end_date": "2026-02-01"},
    }
    run, events, _ = await _run(monkeypatch, [ask] * 6 + [{"thought": "done", "action": "conclude"}])
    assert run.status == "completed"
    assert calls["n"] == 4  # settings.agent_max_news_calls
    exhausted = [p for t, p in events if t == "observation" and "BUDGET EXHAUSTED" in p["note"]]
    assert len(exhausted) == 2


async def test_tool_exception_reported_as_failure(fresh_env, monkeypatch):
    from app.tools.registry import TOOLS_BY_NAME

    def boom(**kwargs):
        raise RuntimeError("simulated upstream outage")

    monkeypatch.setattr(TOOLS_BY_NAME["get_oil_prices"], "fn", boom)
    run, events, _ = await _run(
        monkeypatch,
        [
            {
                "thought": "prices",
                "action": "tool",
                "tool": "get_oil_prices",
                "args": {"start_date": "2026-01-01", "end_date": "2026-02-01"},
            },
            {"thought": "done", "action": "conclude"},
        ],
    )
    assert run.status == "completed"  # tool failure is evidence, not a crash
    tr = next(p for t, p in events if t == "tool_result")
    assert tr["ok"] is False and "simulated upstream outage" in json.dumps(tr["result"])
    obs = next(p for t, p in events if t == "observation")
    assert "Tool failed" in obs["note"]
