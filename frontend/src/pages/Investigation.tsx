import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import ReactMarkdown from 'react-markdown'
import { api, streamRunEvents } from '../lib/api'
import type { AgentEvent, FarmSummary, RunSummary } from '../lib/api'

// ---------------------------------------------------------------- helpers

const statusDot: Record<string, string> = {
  running: 'bg-warn animate-pulse',
  completed: 'bg-good',
  failed: 'bg-crit',
}

function timeAgo(iso: string) {
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  if (s < 90) return 'just now'
  if (s < 3600) return `${Math.round(s / 60)}m ago`
  if (s < 86400) return `${Math.round(s / 3600)}h ago`
  return `${Math.round(s / 86400)}d ago`
}

function Json({ value }: { value: unknown }) {
  return (
    <pre className="mt-2 max-h-64 overflow-auto rounded-lg bg-ink/[0.04] p-3 text-[11.5px] leading-relaxed">
      {JSON.stringify(value, null, 2)}
    </pre>
  )
}

function LlmChip({ llm }: { llm?: unknown }) {
  if (!llm) return null
  return (
    <span className="rounded-full bg-ink/5 px-2 py-0.5 text-[10.5px] font-medium text-ink-3">
      {String(llm)}
    </span>
  )
}

// ------------------------------------------------------------ event cards

function EventCard({ event }: { event: AgentEvent }) {
  const p = event.payload as Record<string, any>
  switch (event.type) {
    case 'status':
      return (
        <div className="flex justify-center">
          <span className="rounded-full bg-ink/5 px-3 py-1 text-[11.5px] font-medium text-ink-2">
            {p.state === 'running' ? `Investigating: ${p.question}` : `Run ${p.state}`}
          </span>
        </div>
      )
    case 'plan':
      return (
        <div className="card p-4">
          <div className="flex items-center gap-2">
            <span className="text-[12px] font-semibold text-series-index">Step {p.step} · Planner</span>
            <LlmChip llm={p.llm} />
          </div>
          <p className="mt-1.5 text-[13.5px] leading-relaxed text-ink">{p.thought}</p>
          {p.action === 'tool' ? (
            <div className="mt-2 flex flex-wrap items-center gap-2 text-[12px]">
              <span className="rounded-md bg-series-index/10 px-2 py-1 font-mono font-medium text-series-index">
                {p.tool}
              </span>
              <span className="font-mono text-ink-3">{JSON.stringify(p.args)}</span>
            </div>
          ) : (
            <span className="mt-2 inline-block rounded-md bg-good/10 px-2 py-1 text-[12px] font-medium text-good">
              concluding investigation
            </span>
          )}
        </div>
      )
    case 'tool_result':
      return (
        <details className="card ml-6 p-3 open:pb-4">
          <summary className="cursor-pointer select-none text-[12.5px] text-ink-2">
            <span className={`mr-2 inline-block h-2 w-2 rounded-full ${p.ok ? 'bg-good' : 'bg-crit'}`} />
            <span className="font-mono font-medium">{p.tool}</span>
            {p.ok ? ' returned' : ' failed'} — expand raw result
          </summary>
          <Json value={p.result} />
        </details>
      )
    case 'observation':
      return (
        <div className="card ml-6 border-l-2 border-l-series-eia p-3.5">
          <span className="mr-2 rounded bg-series-eia/10 px-1.5 py-0.5 text-[11px] font-semibold text-series-eia">
            {p.id}
          </span>
          <span className="text-[13px] leading-relaxed text-ink-2">{p.note}</span>
        </div>
      )
    case 'report_draft':
      return (
        <details className="card p-3">
          <summary className="cursor-pointer select-none text-[12.5px] text-ink-2">
            Draft report (cycle {p.cycle}) <LlmChip llm={p.llm} />
          </summary>
          <div className="md mt-2">
            <ReactMarkdown>{p.markdown}</ReactMarkdown>
          </div>
        </details>
      )
    case 'critique': {
      const pass = p.verdict === 'pass'
      return (
        <div className={`card border-l-2 p-4 ${pass ? 'border-l-good' : 'border-l-warn'}`}>
          <div className="flex items-center gap-2">
            <span className="text-[12px] font-semibold">Critic verdict</span>
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                pass ? 'bg-good/10 text-good' : 'bg-warn/15 text-amber-700'
              }`}
            >
              {pass ? '✓ pass' : '↻ revise'}
            </span>
            <LlmChip llm={p.llm} />
          </div>
          {p.issues?.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-5 text-[12.5px] text-ink-2">
              {p.issues.map((issue: string, i: number) => (
                <li key={i}>{issue}</li>
              ))}
            </ul>
          )}
        </div>
      )
    }
    case 'cross_check': {
      const concur = p.verdict === 'concur'
      const unavailable = p.verdict === 'unavailable'
      return (
        <div className={`card border-l-2 p-4 ${concur ? 'border-l-good' : unavailable ? 'border-l-ink/20' : 'border-l-warn'}`}>
          <div className="flex items-center gap-2">
            <span className="text-[12px] font-semibold">Independent cross-check</span>
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                concur ? 'bg-good/10 text-good' : unavailable ? 'bg-ink/5 text-ink-3' : 'bg-warn/15 text-amber-700'
              }`}
            >
              {concur ? '✓ concurs' : unavailable ? 'unavailable' : '≠ dissents'}
            </span>
            <LlmChip llm={p.llm} />
            {p.independent === false && (
              <span className="rounded-full bg-warn/15 px-2 py-0.5 text-[10.5px] text-amber-700">
                same provider (fallback) — not independent
              </span>
            )}
          </div>
          {p.note && <p className="mt-1.5 text-[12.5px] text-ink-3">{p.note}</p>}
          {p.own_conclusion && (
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-2">
              <span className="font-medium text-ink">Its own read of the evidence:</span>{' '}
              {p.own_conclusion}
            </p>
          )}
          {p.disagreements?.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-5 text-[12.5px] text-ink-2">
              {p.disagreements.map((d: string, i: number) => (
                <li key={i}>{d}</li>
              ))}
            </ul>
          )}
        </div>
      )
    }
    case 'report':
      return (
        <div className="card border-series-index/30 p-6">
          <div className="mb-3 flex items-center gap-2">
            <span className="text-[12px] font-semibold uppercase tracking-wide text-series-index">
              Intelligence brief
            </span>
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                p.verdict === 'pass' ? 'bg-good/10 text-good' : 'bg-warn/15 text-amber-700'
              }`}
            >
              verified: {p.verdict}
            </span>
            {p.cross_verdict && (
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                  String(p.cross_verdict).startsWith('concur')
                    ? 'bg-good/10 text-good'
                    : String(p.cross_verdict).startsWith('dissent')
                      ? 'bg-warn/15 text-amber-700'
                      : 'bg-ink/5 text-ink-3'
                }`}
              >
                cross-check: {p.cross_verdict}
              </span>
            )}
          </div>
          <div className="md">
            <ReactMarkdown>{p.markdown}</ReactMarkdown>
          </div>
        </div>
      )
    case 'usage':
      return (
        <div className="flex justify-center gap-2">
          {Object.entries(p).map(([provider, u]: [string, any]) => (
            <span key={provider} className="rounded-full bg-ink/5 px-3 py-1 text-[11px] text-ink-3">
              {provider}: {u.calls} calls · {u.input_tokens + u.output_tokens} tokens
            </span>
          ))}
        </div>
      )
    case 'error':
      return <div className="card border-crit/40 p-4 text-[13px] text-crit">{p.message}</div>
    default:
      return null
  }
}

// ------------------------------------------------------------------ page

export default function Investigation() {
  const { runId } = useParams()
  const navigate = useNavigate()
  const [farms, setFarms] = useState<FarmSummary[]>([])
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [events, setEvents] = useState<AgentEvent[]>([])
  const [live, setLive] = useState(false)
  const [farmId, setFarmId] = useState('cushing')
  const [question, setQuestion] = useState('')
  const [starting, setStarting] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)

  const refreshRuns = useCallback(() => {
    api.runs().then(setRuns).catch(() => {})
  }, [])

  useEffect(() => {
    api.farms().then(setFarms).catch(() => {})
    refreshRuns()
  }, [refreshRuns])

  useEffect(() => {
    if (!runId) return
    setEvents([])
    setLive(true)
    const stop = streamRunEvents(
      runId,
      (e) => setEvents((prev) => [...prev, e].sort((a, b) => a.seq - b.seq)),
      () => {
        setLive(false)
        refreshRuns()
      },
    )
    return stop
  }, [runId, refreshRuns])

  useEffect(() => {
    if (live) bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [events, live])

  const start = async () => {
    setStarting(true)
    try {
      const { run_id } = await api.createRun(farmId, question)
      setQuestion('')
      refreshRuns()
      navigate(`/investigations/${run_id}`)
    } finally {
      setStarting(false)
    }
  }

  return (
    <div className="grid grid-cols-[280px_1fr] gap-6">
      <aside className="space-y-4">
        <div className="card space-y-3 p-4">
          <h2 className="text-[13px] font-semibold">New investigation</h2>
          <select
            value={farmId}
            onChange={(e) => setFarmId(e.target.value)}
            className="w-full rounded-lg border border-hairline bg-surface px-3 py-2 text-[13px]"
          >
            {farms.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name}
              </option>
            ))}
          </select>
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            rows={3}
            placeholder="Optional — default: investigate current storage trend and anomalies"
            className="w-full resize-none rounded-lg border border-hairline bg-surface px-3 py-2 text-[13px] placeholder:text-ink-3"
          />
          <button
            onClick={start}
            disabled={starting}
            className="w-full rounded-lg bg-ink py-2 text-[13px] font-medium text-white transition-opacity hover:opacity-85 disabled:opacity-40"
          >
            {starting ? 'Starting…' : 'Launch agent'}
          </button>
        </div>

        <div className="card divide-y divide-hairline">
          {runs.length === 0 && (
            <div className="p-4 text-[12.5px] text-ink-3">No investigations yet.</div>
          )}
          {runs.map((r) => (
            <button
              key={r.id}
              onClick={() => navigate(`/investigations/${r.id}`)}
              className={`block w-full px-4 py-3 text-left transition-colors hover:bg-ink/[0.03] ${
                r.id === runId ? 'bg-ink/[0.04]' : ''
              }`}
            >
              <div className="flex items-center gap-2">
                <span className={`h-2 w-2 rounded-full ${statusDot[r.status] ?? 'bg-ink-3'}`} />
                <span className="text-[12.5px] font-medium">{r.farm_id}</span>
                <span className="ml-auto text-[11px] text-ink-3">{timeAgo(r.created_at)}</span>
              </div>
              <p className="mt-1 line-clamp-2 text-[12px] leading-snug text-ink-2">{r.question}</p>
            </button>
          ))}
        </div>
      </aside>

      <section className="min-w-0">
        {!runId ? (
          <div className="card p-10 text-center text-[13.5px] text-ink-2">
            Launch an investigation to watch the agent plan, call tools, gather evidence and
            verify its own report — live.
          </div>
        ) : (
          <div className="space-y-3">
            {live && (
              <div className="flex items-center gap-2 text-[12px] font-medium text-ink-2">
                <span className="h-2 w-2 animate-pulse rounded-full bg-warn" /> agent working —
                streaming live
              </div>
            )}
            {events.map((e) => (
              <EventCard key={e.seq} event={e} />
            ))}
            <div ref={bottomRef} />
          </div>
        )}
      </section>
    </div>
  )
}
