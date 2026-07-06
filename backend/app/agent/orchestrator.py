"""The agent loop: plan -> act -> observe, then synthesize -> verify.

Custom orchestrator rather than a framework: the loop is ~200 lines, every
step emits a typed event (persisted + streamed), budgets bound the autonomy,
and the critic runs on a different provider than the synthesizer.
"""

import asyncio
import json
from dataclasses import dataclass
from datetime import date

from sqlmodel import select

from app.agent.events import RunEmitter
from app.agent.prompts import (
    ANALYST_SYSTEM,
    ANALYST_USER,
    CRITIC_SYSTEM,
    CRITIC_USER,
    PLANNER_SYSTEM,
    PLANNER_USER,
    SYNTHESIZER_SYSTEM,
    SYNTHESIZER_USER,
    VERIFIER_SYSTEM,
    VERIFIER_USER,
)
from app.config import get_settings
from app.db.models import Farm, Run
from app.db.session import session
from app.llm.router import AllProvidersFailed, Role, get_router, parse_json_response
from app.tools.registry import TOOLS_BY_NAME, catalog_for_prompt


@dataclass
class Evidence:
    id: str
    tool: str
    args: dict
    note: str

    def render(self) -> str:
        return f"[{self.id}] (tool={self.tool}, args={json.dumps(self.args)}) {self.note}"


def _render_evidence(evidence: list[Evidence]) -> str:
    return "\n".join(e.render() for e in evidence) if evidence else "(none yet)"


def _farms_line() -> str:
    with session() as s:
        farms = s.exec(select(Farm)).all()
    return "; ".join(f"{f.id} ({f.name}, {f.country})" for f in farms)


async def _ask_json(router, role: Role, system: str, user: str, prefer_provider: str | None = None):
    """One structured LLM call with a single malformed-JSON retry.
    Returns (parsed_dict, llm_response)."""
    resp = await router.complete(role, system, user, json_mode=True, prefer_provider=prefer_provider)
    try:
        return parse_json_response(resp.text), resp
    except (json.JSONDecodeError, ValueError):
        resp = await router.complete(
            role,
            system,
            user + "\n\nYour previous reply was not valid JSON. Reply with ONLY valid JSON.",
            json_mode=True,
            prefer_provider=prefer_provider,
        )
        return parse_json_response(resp.text), resp


def _tldr(draft: str) -> str:
    """The report's first section (its conclusion), for independent checking."""
    body = draft.split("## ", 1)[-1]
    return "## " + body.split("\n## ")[0].strip()


async def run_investigation(run_id: str) -> None:
    settings = get_settings()
    router = get_router()
    emitter = RunEmitter(run_id)

    with session() as s:
        run = s.get(Run, run_id)
        question = run.question
        farm_id = run.farm_id

    budgets = {"news": settings.agent_max_news_calls, "scenes": 2}
    evidence: list[Evidence] = []
    catalog = catalog_for_prompt()
    farms = _farms_line()

    emitter.emit("status", {"state": "running", "question": question, "farm": farm_id})
    try:
        for step in range(1, settings.agent_max_steps + 1):
            planner_system = PLANNER_SYSTEM.format(
                catalog=catalog,
                farms=farms,
                today=date.today().isoformat(),
                budgets=json.dumps(budgets),
            )
            planner_user = PLANNER_USER.format(
                question=question,
                evidence=_render_evidence(evidence),
                steps_used=step - 1,
                max_steps=settings.agent_max_steps,
            )
            decision, resp = await _ask_json(router, Role.PLANNER, planner_system, planner_user)
            thought = decision.get("thought", "")
            action = decision.get("action", "conclude")
            emitter.emit(
                "plan",
                {
                    "step": step,
                    "thought": thought,
                    "action": action,
                    "tool": decision.get("tool"),
                    "args": decision.get("args", {}),
                    "llm": f"{resp.provider}/{resp.model}",
                },
            )
            if action != "tool":
                break

            tool_name = decision.get("tool", "")
            args = decision.get("args") or {}
            spec = TOOLS_BY_NAME.get(tool_name)
            if spec is None:
                evidence.append(
                    Evidence(f"E{len(evidence)+1}", tool_name, args, f"ERROR: unknown tool '{tool_name}'.")
                )
                emitter.emit("observation", {"id": evidence[-1].id, "note": evidence[-1].note})
                continue
            if spec.counts_against and budgets.get(spec.counts_against, 0) <= 0:
                evidence.append(
                    Evidence(
                        f"E{len(evidence)+1}", tool_name, args,
                        f"BUDGET EXHAUSTED: no {spec.counts_against} budget left; work with existing evidence.",
                    )
                )
                emitter.emit("observation", {"id": evidence[-1].id, "note": evidence[-1].note})
                continue

            args = {k: v for k, v in args.items() if k in spec.params}
            emitter.emit("tool_call", {"step": step, "tool": tool_name, "args": args})
            try:
                result = await asyncio.to_thread(spec.fn, **{k: str(v) for k, v in args.items()})
                ok, result_json = True, json.dumps(result, default=str)
            except Exception as e:  # noqa: BLE001 — tool failures are evidence, not crashes
                ok, result_json = False, json.dumps({"error": f"{type(e).__name__}: {e}"})
            if spec.counts_against and ok:
                budgets[spec.counts_against] -= 1
            emitter.emit(
                "tool_result",
                {"step": step, "tool": tool_name, "ok": ok, "result": json.loads(result_json)},
            )

            if ok:
                try:
                    analyst = await router.complete(
                        Role.ANALYST,
                        ANALYST_SYSTEM,
                        ANALYST_USER.format(
                            tool=tool_name,
                            args=json.dumps(args),
                            result=result_json[: settings.agent_tool_result_max_chars],
                        ),
                    )
                    note = analyst.text.strip()
                except AllProvidersFailed:
                    note = result_json[:600]  # degrade gracefully: raw truncated result
            else:
                note = f"Tool failed: {result_json[:300]}"
            evidence.append(Evidence(f"E{len(evidence)+1}", tool_name, args, note))
            emitter.emit("observation", {"id": evidence[-1].id, "note": note})

        # ---- synthesis + cross-provider verification --------------------
        critique_section = ""
        draft, verdict = "", "unverified"
        for cycle in range(2):
            synth = await router.complete(
                Role.SYNTHESIZER,
                SYNTHESIZER_SYSTEM,
                SYNTHESIZER_USER.format(
                    question=question,
                    evidence=_render_evidence(evidence),
                    critique_section=critique_section,
                ),
                temperature=0.3,
            )
            draft = synth.text.strip()
            emitter.emit("report_draft", {"cycle": cycle + 1, "markdown": draft, "llm": f"{synth.provider}/{synth.model}"})

            critique, cresp = await _ask_json(
                router,
                Role.CRITIC,
                CRITIC_SYSTEM,
                CRITIC_USER.format(question=question, evidence=_render_evidence(evidence), draft=draft),
            )
            verdict = critique.get("verdict", "pass")
            issues = critique.get("issues", [])
            emitter.emit(
                "critique",
                {"cycle": cycle + 1, "verdict": verdict, "issues": issues, "llm": f"{cresp.provider}/{cresp.model}"},
            )
            if verdict == "pass":
                break
            critique_section = (
                "\nA verification critic found these issues in your previous draft — fix them:\n- "
                + "\n- ".join(str(i) for i in issues)
            )

        # ---- independent cross-provider check of the conclusion ---------
        # Different seam than the critic: the critic audits the draft against
        # the evidence; the verifier re-derives the conclusion from the
        # evidence alone, on whichever provider did NOT write the draft, and
        # the two conclusions are reconciled if they disagree.
        other = "gemini" if synth.provider == "groq" else "groq"
        cross_verdict = "unavailable"
        check = vresp = None
        try:
            check, vresp = await _ask_json(
                router,
                Role.VERIFIER,
                VERIFIER_SYSTEM,
                VERIFIER_USER.format(
                    question=question,
                    evidence=_render_evidence(evidence),
                    conclusion=_tldr(draft),
                ),
                prefer_provider=other,
            )
        except Exception as e:  # noqa: BLE001 — the cross-check is optional: a
            # malformed verifier reply must never discard a critic-passed report.
            emitter.emit("cross_check", {"verdict": "unavailable", "note": f"{type(e).__name__}: {e}"})
        if check is not None:
            independent = vresp.provider != synth.provider
            raw_verdict = check.get("verdict", "concur")
            disagreements = [str(d) for d in check.get("disagreements", [])]
            if raw_verdict == "dissent" and not disagreements:
                disagreements = [str(check.get("own_conclusion", "verifier dissents"))]
            emitter.emit(
                "cross_check",
                {
                    "verdict": raw_verdict,
                    "own_conclusion": check.get("own_conclusion", ""),
                    "disagreements": disagreements,
                    "independent": independent,
                    "synthesizer_llm": f"{synth.provider}/{synth.model}",
                    "llm": f"{vresp.provider}/{vresp.model}",
                },
            )
            if raw_verdict == "dissent":
                # If any step below fails, the dissent stays recorded and the
                # original, critic-passed draft ships unchanged.
                cross_verdict = "dissent-unreconciled"
                reconcile_section = (
                    "\nAn INDEPENDENT model on a different provider re-derived the conclusion "
                    "from the same evidence and disagrees with your draft:\n- "
                    + "\n- ".join(disagreements)
                    + "\nReconcile: adopt the correction where the evidence supports it, or "
                    "keep your conclusion and state the disagreement explicitly in the TL;DR. "
                    "Either way the Confidence section must reflect that two models read the "
                    "same evidence differently."
                )
                try:
                    resynth = await router.complete(
                        Role.SYNTHESIZER,
                        SYNTHESIZER_SYSTEM,
                        SYNTHESIZER_USER.format(
                            question=question,
                            evidence=_render_evidence(evidence),
                            critique_section=reconcile_section,
                        ),
                        temperature=0.3,
                    )
                    new_draft = resynth.text.strip()
                    # The verdict must describe the draft that ships — re-run
                    # the critic on the reconciled text before adopting it.
                    recheck, cresp = await _ask_json(
                        router,
                        Role.CRITIC,
                        CRITIC_SYSTEM,
                        CRITIC_USER.format(
                            question=question, evidence=_render_evidence(evidence), draft=new_draft
                        ),
                    )
                    synth, draft = resynth, new_draft
                    verdict = recheck.get("verdict", "pass")
                    emitter.emit(
                        "report_draft",
                        {"cycle": "reconcile", "markdown": draft, "llm": f"{synth.provider}/{synth.model}"},
                    )
                    emitter.emit(
                        "critique",
                        {
                            "cycle": "reconcile",
                            "verdict": verdict,
                            "issues": recheck.get("issues", []),
                            "llm": f"{cresp.provider}/{cresp.model}",
                        },
                    )
                    cross_verdict = "dissent-reconciled"
                except Exception:  # noqa: BLE001 — ship the critiqued original
                    pass
            else:
                cross_verdict = "concur" if independent else "concur-same-provider"

        emitter.emit("report", {"markdown": draft, "verdict": verdict, "cross_verdict": cross_verdict})
        emitter.emit("usage", router.usage)
        emitter.finish("completed", report_md=draft, verdict=verdict, cross_verdict=cross_verdict)
    except AllProvidersFailed as e:
        emitter.emit("error", {"message": str(e)})
        emitter.finish("failed")
    except Exception as e:  # noqa: BLE001 — surface anything else to the UI
        emitter.emit("error", {"message": f"{type(e).__name__}: {e}"})
        emitter.finish("failed")
