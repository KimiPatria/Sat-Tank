// Typed client for the FastAPI backend. One place defines the API contract.

export interface LatestIndex {
  date: string
  value: number
  ci_low: number
  ci_high: number
  n_tanks: number
}

export interface FarmSummary {
  id: string
  name: string
  country: string
  n_scenes: number
  n_tanks: number
  latest_index: LatestIndex | null
}

export interface IndexPoint {
  date: string
  value: number
  ci_low: number
  ci_high: number
  n_tanks: number
  scene_id: number
}

export interface RunSummary {
  id: string
  farm_id: string
  question: string
  status: 'running' | 'completed' | 'failed'
  verdict: string | null
  cross_verdict: string | null
  created_at: string
}

export interface RunDetail extends RunSummary {
  report_md: string | null
}

export interface AgentEvent {
  run_id: string
  seq: number
  // plan | tool_call | tool_result | observation | critique | cross_check
  // | report_draft | report | usage | error | status
  type: string
  payload: Record<string, unknown>
  ts: string
}

export interface Measurement {
  fullness: number | null
  fullness_sigma: number | null
  quality: number
  crescent_px: number
  issues: string
}

export interface Detection {
  id: number
  tank_id: number | null
  x: number
  y: number
  w: number
  h: number
  confidence: number
  source: string
  status: string
  flag_reason: string | null
  measurement: Measurement | null
}

export interface SceneDetections {
  scene: {
    id: number
    farm_id: string
    date: string
    width: number
    height: number
    sun_elevation: number
    sun_azimuth: number
  }
  detections: Detection[]
}

export interface ReviewItem {
  detection_id: number
  scene_id: number
  farm_id: string
  date: string
  x: number
  y: number
  w: number
  h: number
  source: string
  status: string
  flag_reason: string | null
  priority: number
  priority_reasons: string[]
  measurement: {
    fullness: number | null
    fullness_sigma: number | null
    quality: number
    issues: string
  } | null
}

// ------------------------------------------------------- validation payloads

export interface SweepVariant {
  fullness: number | null
  error: number | null
  sigma: number | null
  quality: number
  issues: string[]
  refused: boolean
}

export interface SweepCase {
  case_id: number
  fullness_true: number
  sun_elevation: number
  radius_px: number
  noise_sigma: number
  physics_expects_refusal: boolean
  base: SweepVariant
  enhanced: SweepVariant
}

export interface SweepVariantStats {
  n_cases: number
  n_measured: number
  refusal_rate: number
  refusal_alignment: number
  mae?: number
  bias?: number
  rmse?: number
  sigma_coverage_1s?: number
  sigma_coverage_2s?: number
  by_elevation?: Record<string, { n: number; refusal_rate: number | null; mae: number | null }>
}

export interface SyntheticSweep {
  grid: Record<string, unknown>
  summary: {
    base: SweepVariantStats
    enhanced: SweepVariantStats
    enhancement: {
      n_paired: number
      mae_base?: number
      mae_enhanced?: number
      mae_delta?: number
      enhanced_better_frac?: number
      verdict?: string
      refusals_base: number
      refusals_enhanced: number
    }
  }
  cases: SweepCase[]
}

export interface EiaOverlay {
  farm: string
  note?: string
  aligned_pairs?: number
  pearson_r?: number
  direction_agreement?: number | null
  direction_n?: number
  direction_ci95?: [number, number]
  interpretation?: string
  overlay?: {
    date: string
    index: number
    index_ci_low: number
    index_ci_high: number
    eia_kbbl: number
    index_z: number
    eia_z: number
  }[]
}

export interface BacktestScore {
  n: number
  hits: number
  hit_rate: number | null
  hit_rate_ci95: [number, number]
  mean_fwd_return_pct: number | null
  distinguishable_from_chance: boolean
}

export interface Backtest {
  farm: string
  note?: string
  signal_definition?: string
  n_index_points?: number
  n_signals?: number
  n_actionable?: number
  scores_all_signals?: Record<string, BacktestScore>
  scores_actionable_only?: Record<string, BacktestScore>
  verdict?: string
  caveats?: string[]
  signals?: {
    date: string
    index_change: number
    exceeds_measurement_ci: boolean
    direction: string
    hypothesis: string
    forward: Record<string, { return_pct: number; hit: boolean | null } | null>
  }[]
}

export interface AbVariant {
  fullness: number | null
  sigma: number | null
  quality: number
  issues: string
}

export interface AbCompare {
  scene_id: number
  summary: {
    tanks: number
    usable_base: number
    usable_enhanced: number
    n_both_measured: number
    mean_abs_delta_fullness: number | null
    note: string
  }
  tanks: {
    tank_id: number
    x: number
    y: number
    w: number
    h: number
    base: AbVariant
    enhanced: AbVariant
    delta_fullness: number | null
  }[]
}

export interface SceneSummary {
  id: number
  date: string
  cloud_cover: number
  aoi_cloud_frac: number | null
  sun_elevation: number
  sun_azimuth: number
  width: number
  height: number
}

export interface PriceSeries {
  symbol: string
  weekly_closes?: { date: string; close: number }[]
  points?: { date: string; close: number }[]
  pct_change: number
}

export interface EiaSeries {
  series: string
  unit: string
  points: { date: string; kbbl: number }[]
  latest: { date: string; kbbl: number }
}

export interface Correlation {
  farm: string
  pearson_r?: number
  aligned_pairs?: number
  interpretation?: string
  note?: string
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`/api${path}`, init)
  if (!resp.ok) throw new Error(`${resp.status} ${await resp.text()}`)
  return resp.json()
}

export const api = {
  farms: () => req<FarmSummary[]>('/farms'),
  farmIndex: (farmId: string) => req<IndexPoint[]>(`/farms/${farmId}/index`),
  runs: () => req<RunSummary[]>('/runs'),
  run: (id: string) => req<RunDetail>(`/runs/${id}`),
  createRun: (farm_id: string, question: string) =>
    req<{ run_id: string }>('/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ farm_id, question }),
    }),
  sceneDetections: (sceneId: number) => req<SceneDetections>(`/scenes/${sceneId}/detections`),
  sceneImageUrl: (sceneId: number, enhanced = false) =>
    `/api/scenes/${sceneId}/image${enhanced ? '?enhanced=true' : ''}`,
  sceneAbCompare: (sceneId: number) => req<AbCompare>(`/scenes/${sceneId}/ab_compare`),
  farmScenes: (farmId: string) => req<SceneSummary[]>(`/farms/${farmId}/scenes`),
  validationSynthetic: () => req<SyntheticSweep>('/validation/synthetic'),
  validationCaseImageUrl: (caseId: number, enhanced = false) =>
    `/api/validation/synthetic/case/${caseId}/image${enhanced ? '?enhanced=true' : ''}`,
  validationEia: (farmId: string) => req<EiaOverlay>(`/validation/eia?farm_id=${farmId}`),
  backtest: (farmId: string) => req<Backtest>(`/backtest?farm_id=${farmId}`),
  reviewQueue: () => req<ReviewItem[]>('/review/queue'),
  review: (detectionId: number, body: { action: string; x?: number; y?: number; w?: number; h?: number }) =>
    req<{ status: string }>(`/review/${detectionId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  prices: (start: string, end: string) => req<PriceSeries>(`/market/prices?start=${start}&end=${end}`),
  eia: (start: string, end: string) => req<EiaSeries>(`/market/eia?start=${start}&end=${end}`),
  correlation: (farmId: string) => req<Correlation>(`/market/correlation?farm_id=${farmId}`),
  exportLabels: () => req<Record<string, unknown>>('/export/labels', { method: 'POST' }),
}

/** Subscribe to a run's event stream. The backend replays persisted events
 *  first, then streams live ones; duplicates (e.g. after an EventSource
 *  reconnect) are filtered by seq. Returns an unsubscribe function. */
export function streamRunEvents(
  runId: string,
  onEvent: (e: AgentEvent) => void,
  onDone?: () => void,
): () => void {
  const es = new EventSource(`/api/runs/${runId}/events`)
  const seen = new Set<number>()
  es.onmessage = (msg) => {
    const event: AgentEvent = JSON.parse(msg.data)
    if (seen.has(event.seq)) return
    seen.add(event.seq)
    onEvent(event)
    const state = (event.payload as { state?: string }).state
    if (event.type === 'status' && (state === 'completed' || state === 'failed')) {
      es.close()
      onDone?.()
    }
  }
  es.onerror = () => {
    // EventSource auto-reconnects; the seq filter makes replays harmless.
  }
  return () => es.close()
}
