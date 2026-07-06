# Satellite Oil Storage Intelligence

An autonomous agent that monitors crude-oil storage farms from free Sentinel-2
satellite imagery. Floating-roof tanks cast an internal shadow that grows as
the roof sinks; the system measures it across every tank in a farm, builds a
farm-level **fullness index** with honest uncertainty, validates it against the
EIA's published inventory numbers, and runs an LLM agent that autonomously
investigates anomalies — pulling extra imagery, news and price data as *it*
decides — then verifies its own report with a second model before publishing.

Everything runs on free tiers. The whole stack is watchable: the web UI streams
the agent's planning, tool calls, evidence and self-critique live, and includes
a review interface where human corrections to tank detections feed the next
(offline) detector training run.

**The constraint that shaped the design:** at Sentinel-2's 10 m/pixel a tank
shadow is 1–8 px — no single tank is measurable. The system leans into that:
per-tank estimates carry physics-derived quality weights, only the many-tank
aggregate is treated as signal, the estimator *refuses* to output numbers when
sun geometry makes measurement impossible, and the index is validated against
ground truth rather than asserted. See [docs/architecture.md](docs/architecture.md).

## Stack

- **Backend** — FastAPI · SQLite · rasterio (windowed COG reads) · onnxruntime
  (frozen detector, inference only) · custom agent loop with typed SSE events ·
  Groq ↔ Gemini role router with rate-limit fallback
- **Frontend** — React 19 · Vite · TypeScript · Tailwind v4 · Recharts
- **Training (offline)** — YOLO11n on OSM-bootstrapped weak labels + human
  review corrections → ONNX export. Separate environment; the backend cannot train.

## Quick start

Prereqs: Python 3.12 (or [uv](https://docs.astral.sh/uv/), which installs it),
Node 20+. Copy `.env.example` → `.env` and fill the three free keys.

```bash
# 1. backend
cd backend
uv sync
uv run python cli.py bootstrap-tanks --farm cushing   # tank footprints from OSM
uv run python cli.py ingest --farm cushing --months 18 # Sentinel-2 chips (~10 min)
uv run python cli.py measure --farm cushing            # shadow measurement + index
uv run uvicorn app.main:app --port 8000

# 2. frontend (second terminal)
cd frontend
npm install
npm run dev            # http://localhost:5173
```

Open the dashboard, then launch an investigation and watch the agent work.

## Demo walkthrough

1. **Dashboard** — fullness index with 95% CI band, stacked against EIA ground
   truth and WTI price (aligned panels, never dual axes), plus the index↔EIA
   correlation — the number that keeps the whole approach honest.
2. **Investigations** — launch a run; watch the planner think step-by-step,
   call tools, condense evidence, draft a report, get audited by a critic on a
   different LLM provider, and then have its *conclusion* independently
   re-derived by the provider that didn't write it — disagreements are
   reconciled before publishing. Every run is persisted and replayable.
3. **Review** — a prioritized queue: flagged geometry problems and the
   least-confident measurements first (active learning), each with its error
   bar. Confirm / reject / drag-adjust boxes (keys `c` / `r` / `a`); *Export
   YOLO dataset* writes your corrections into the training set.
4. **Validation** — the honesty page. A synthetic ground-truth sweep (exact
   recovery error, refusal-physics alignment, whether the reported ±1σ
   actually covers the errors), the answer to "does image enhancement help?"
   (measured: it doesn't — it makes MAE worse), the index↔EIA overlay with
   directional-agreement confidence intervals, and a price backtest that
   reports its own lack of edge honestly.
5. **Training** (optional, offline) — see [training/README.md](training/README.md);
   produces `models/tank_detector.onnx`, which the backend serves frozen.

## Uncertainty, end to end

Every per-tank measurement carries a physics-derived 1σ error bar (area noise
self-estimated per chip → closed-form propagation through the shadow
geometry), calibrated so ±1σ covers ~2/3 of the estimator's actual errors on
synthetic ground truth (no real-world per-tank truth exists — that caveat is
the whole point of the Validation page). The farm index CI is a parametric bootstrap over both tank
sampling and those sigmas; anomalies report whether they exceed the
measurement CI (vs just series volatility); scenes get a good/degraded/
unusable grade with recorded skip reasons; and the agent's prompts require its
confidence wording to cite these numbers — with a critic that rejects
confidence claims lacking numeric grounding.

## Tests

```bash
cd backend && uv run pytest
```

59 tests: the shadow estimator against synthetically rendered tanks with exact
ground truth (recovery, cloud rejection, sun-geometry refusal, wrong-side
shadow), sigma calibration (error-bar coverage on synthetic renders), the
validation sweep and enhancement A/B, scene quality grading, backtest math on
constructed series with known answers, review-queue prioritization, LLM
provider fallback under simulated rate limits, and the agent loop with a
scripted fake LLM (event ordering, budgets, tool-failure tolerance,
cross-provider dissent → reconciliation).

## Repository layout

```
backend/    FastAPI app: ingest, cv, agent, llm router, api, tests, cli.py
frontend/   React app: Dashboard, Investigation (live SSE), Review
training/   offline YOLO pipeline → models/tank_detector.onnx (frozen)
docs/       architecture.md — design decisions and honest limitations
data/       (gitignored) chips, SQLite db, label exports
```
