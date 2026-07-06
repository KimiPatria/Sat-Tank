# Architecture

## The problem, honestly stated

Floating-roof crude tanks reveal their fill level through the shadow their rim
casts on the sunken roof. Sentinel-2 imagery is free but 10 m/pixel: that
shadow is 1–8 pixels. **No single tank is precisely measurable at this
resolution.** The design decision that follows from this constraint is the
core of the project: measure every tank anyway, attach an honest quality
weight to each measurement, and only treat the **farm-level aggregate**
(quality-weighted mean over ~100 tanks, with a bootstrap CI) as signal. The
aggregate is then validated against the EIA's published weekly Cushing
inventory — public ground truth — so the index's credibility is a measured
correlation, not a claim.

## System overview

```
              ┌──────────────────────────── offline ────────────────────────────┐
              │  training/: build_dataset.py → train.py (YOLO11n) → ONNX export │
              └───────────────▲──────────────────────────────┬──────────────────┘
                    label export (files)          frozen models/tank_detector.onnx
                              │                               ▼
┌─────────────────────────────┴───────────────────────────────────────────────┐
│ backend/ (FastAPI, SQLite, onnxruntime — inference only)                    │
│                                                                             │
│  ingest: STAC search → windowed COG reads → chips (PNG + npz)               │
│  cv:     OSM tank bootstrap · shadow-fill estimator · farm index            │
│  agent:  planner ⇄ tools ⇄ analyst → synthesizer → critic  (typed events)   │
│  llm:    role router: Groq ↔ Gemini with 429/5xx fallback                   │
│  api:    REST + SSE event stream + review endpoints                         │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ /api (JSON + SSE)
                       ┌───────────────▼───────────────┐
                       │ frontend/ (React + Vite + TS) │
                       │ Dashboard · Investigation ·   │
                       │ Review (human corrections)    │
                       └───────────────────────────────┘
```

## The fill-level estimator (`backend/app/cv/shadow_fill.py`)

Chosen approach: **classical shadow geometry, not a learned regressor** —
there is no ground-truth per-tank fill data to train on, so a learned head
would be uncheckable. The geometry is closed-form:

1. A rim of freeboard `f` (rim-to-roof distance) under sun elevation `e`
   shadows the roof to depth `L = f / tan(e)` from the up-sun edge.
2. The shadowed region of a disk is the disk minus itself translated `L`
   down-sun; its area has a closed form, strictly monotonic in `L`.
3. Per tank: estimate shadow area by **linear unmixing** (each pixel's
   brightness deficit vs. the lit-roof reference, with rim pixels modelled as
   roof/background mixtures — the crescent lives at the rim, so rim pixels are
   signal, not noise), invert area → `L` → `f` → fullness.
4. Refuse to answer when physics says there is nothing to measure: high sun
   makes the crescent a sub-pixel sliver (`low_sun_sensitivity`), SCL marks
   cloud/cloud-shadow (`cloud`), dark area on the wrong side of the tank means
   it isn't a roof shadow (`geometry_mismatch`).

Every rule above is unit-tested against synthetically rendered tanks where
ground truth is exact — the renderer (`backend/app/cv/synthetic.py`, shared by
tests and the Validation page) implements the same physics forward that the
estimator inverts.

Known calibration assumptions (documented, not hidden): usable shell height
per farm (~12 m), full-tank freeboard 0.5 m, roof-leg clearance 1 m. The index
is **relative**; the EIA correlation is what anchors it to reality.

### Uncertainty, propagated instead of asserted

Each measurement carries `fullness_sigma`, a 1σ error bar derived from the
same geometry as the estimate: per-chip unmixing noise (self-estimated from
interior pixels that physically cannot hold roof shadow), a quantization
floor, and the dominant term — correlated unmixing model error along the
crescent front, which scales with the chord `sqrt(4r² − L²)` (that chord is
also dA/dL, so area error maps to depth error in closed form). The constants
are calibrated against synthetic ground truth so ±1σ covers ~⅔ of actual
errors and ±2σ ~95% (`tests/test_uncertainty.py` enforces this coverage —
if a future change makes the error bar dishonest, the suite fails).

The farm-index CI is a **parametric bootstrap**: resample tanks *and* perturb
each draw by its own sigma, so the band reflects measurement error, not just
who happened to be measurable. `compute_anomalies` reports, per anomaly, both
a z-score (vs series volatility) and whether the move exceeds the endpoints'
combined 95% measurement CI — the agent's doctrine tells it an anomaly that
fits inside the error bars is probably the instrument, not the tanks.

### Scene-level quality gating

`cv/quality.py` rolls per-tank refusals plus scene metadata into one grade —
good / degraded / unusable, with reasons. `inspect_scene` hands the grade to
the planner (unusable = treat as NO DATA); `compute_farm_index` records a
`index_skip_reason` on every scene that contributes no point, and
`get_fullness_series` reports those exclusions as coverage, so a gated week is
never mistaken for a quiet one. The synthesizer must write a Confidence
section grounded in CI widths, coverage and sigmas; the critic rejects
confidence wording with no numeric grounding.

## The agent (`backend/app/agent/`)

A custom ~200-line loop, not a framework — small enough to own, and every step
emits a typed, persisted event so the UI can replay any run:

```
PLANNER (Groq 70B) ──tool──▶ EXECUTOR ──▶ ANALYST (Gemini) ──evidence note──┐
   ▲                                                                        │
   └────────────────────────────────────────────────────────────────────────┘
   └─conclude─▶ SYNTHESIZER (Groq 70B) ─draft─▶ CRITIC (Gemini) ─pass/revise
                        │
                        ▼
        VERIFIER (whichever provider did NOT write the draft)
        re-derives the conclusion from evidence alone ─ concur/dissent
        dissent ─▶ one reconciliation pass, disagreement stated in the report
```

- **Autonomy**: `compute_anomalies` hands the planner z-scores on the index
  series; whether an anomaly deserves imagery back-fill, a news search, or a
  price cross-check is the LLM's decision — visible in the event stream.
- **Bounded**: max 12 steps, 4 news calls, 2 imagery fetches per run.
- **Self-verification**: the critic maps every claim in the draft to evidence
  notes and runs on a **different provider** than the synthesizer, so the
  report is never graded by the model family that wrote it.
- **Cross-provider conclusion check** (a different seam than the critic): the
  verifier gets the evidence and the draft's TL;DR, re-derives its *own*
  conclusion first, and rules concur/dissent. It is routed to whichever
  provider did **not** produce the final draft (`prefer_provider` reorders the
  fallback chain); if fallback collapses both onto one provider the event says
  so (`concur-same-provider`) rather than pretending independence. Dissent
  triggers one reconciliation synthesis; the run stores `cross_verdict`.
- **Degradation**: 429/5xx → one backoff retry → other provider; if the
  analyst is down, raw truncated tool output becomes the evidence note; tool
  exceptions become evidence ("Tool failed: …"), not crashes.

Event types: `status · plan · tool_call · tool_result · observation ·
report_draft · critique · cross_check · report · usage · error` — persisted to
`run_events` and streamed over SSE (subscribe-then-replay, deduped by `seq`).

## Validation & backtesting (the honesty page)

There is no public per-tank fill ground truth, so accuracy is earned two ways
and shown, not claimed (`/validation` in the UI):

- **Synthetic sweep** (`cv/validation.py`): 540 rendered tanks across
  fullness × sun elevation × size × sensor noise. Reports MAE/bias, sigma
  coverage, and *refusal alignment* — the estimator must refuse exactly where
  first-principles physics says the signal is sub-pixel (100% on the current
  grid, with elevations chosen to straddle the boundary).
- **Enhancement A/B** (`cv/enhance.py`): unsharp masking behind a toggle, run
  through the same sweep as a paired comparison, plus a side-by-side on real
  chips. Shipped specifically to answer "does super-resolution-style
  sharpening help at 10 m/px?" with evidence. Measured answer: **it hurts**
  (MAE 0.116 → 0.202 on synthetic truth) — sharpening redistributes contrast;
  it cannot create information the sensor never recorded. The toggle stays,
  because the negative result is the point.
- **EIA overlay**: index vs published Cushing stocks, z-scored on one shared
  axis, with Pearson r *and* week-over-week directional agreement under a
  Wilson 95% interval — "not distinguishable from chance" is a reportable
  outcome, printed in the UI when true.
- **Backtest** (`tools/backtest.py`): index trend signals (only those whose
  change exceeds the endpoints' measurement CI count as actionable) scored
  against forward WTI moves at 1/2/4 weeks, with Wilson CIs, an
  overlapping-windows caveat, and a verdict that says "coin flip" when the
  data says coin flip. The harness is the deliverable, not a claimed edge.

## Review queue (active learning)

`GET /api/review/queue` orders by expected review value — flagged geometry
problems, then lowest-quality / highest-sigma measurements — so the human's
first click corrects the most model error per unit of attention. Corrections
still feed the training export untouched.

## Training/inference boundary

- `training/` has its own environment (torch, ultralytics). The backend
  depends only on `onnxruntime` — it **cannot** train.
- Labels: OSM `storage_tank` polygons projected onto real Sentinel-2 chips
  (no domain gap vs. training on 0.5 m imagery), corrected by human review in
  the web UI, exported as files. Training reads files, never the DB.
- Output: one frozen artifact, `models/tank_detector.onnx`, loaded at startup.
  Absent model = graceful fallback to the OSM registry, so the demo never
  depends on training having run.

## API contract

```
POST /api/runs {farm_id, question?}            → {run_id}
GET  /api/runs/{id}/events                     SSE (replay + live, dedup by seq)
GET  /api/runs, /api/runs/{id}
GET  /api/farms                                farm cards (+ latest index)
GET  /api/farms/{id}/index                     full index series with CI
GET  /api/farms/{id}/scenes
GET  /api/scenes/{id}/image                    chip PNG
GET  /api/scenes/{id}/detections               boxes + per-tank measurements
GET  /api/review/queue?limit=&include_low_confidence=  priority-ordered queue
POST /api/review/{detection_id}                {action: confirm|reject|adjust, x?y?w?h?}
GET  /api/scenes/{id}/image?enhanced=          raw or unsharp-enhanced chip PNG
GET  /api/scenes/{id}/ab_compare               every tank measured raw vs enhanced
GET  /api/validation/synthetic                 ground-truth sweep + A/B verdict
GET  /api/validation/synthetic/case/{i}/image  render one sweep case (?enhanced=)
GET  /api/validation/eia?farm_id=              index vs EIA overlay + direction stats
GET  /api/backtest?farm_id=                    trend signals vs forward WTI moves
GET  /api/market/prices|eia|correlation
POST /api/export/labels                        review-corrected YOLO dataset
GET  /health
```

## Data model (SQLite, one file)

`farms → scenes → measurements ← tanks`, `detections` (review flow, joined to
scenes/tanks), `farm_index` (aggregates), `runs → run_events` (replayable agent
history), `corrections` (audit trail feeding training).

## Free-tier inventory

| Need | Source | Auth |
|---|---|---|
| Sentinel-2 L2A imagery | Element84 Earth Search STAC + AWS public COGs | none |
| Tank footprints | OSM Overpass | none |
| WTI spot prices | FRED `fredgraph.csv` (DCOILWTICO) | none |
| News | GDELT DOC 2.0 | none |
| Cushing ground truth | EIA v2 API | free key |
| LLM (planner/synthesis) | Groq | free key |
| LLM (analyst/critic) | Gemini | free key |

Windowed COG reads keep imagery costs at zero *and* small: each scene fetch is
a few MB of HTTP range requests against a 100 km tile, never a full download.

## Honest limitations

- 10 m/px → farm-level only; single-tank numbers are noise by construction.
- High sun elevation erases the shadow signal → the index has **seasonal
  coverage gaps** at low latitudes / in summer (the estimator refuses, by
  design, rather than guessing).
- Optical imagery → cloudy weeks are missing (SCL-filtered).
- Fixed-roof tanks have no moving shadow — excluded.
- The index is relative, calibrated by correlation against EIA, not absolute
  barrels.
