import { useEffect, useMemo, useState } from 'react'
import {
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../lib/api'
import type { AbCompare, Backtest, EiaOverlay, SceneSummary, SyntheticSweep } from '../lib/api'

const INK3 = '#898781'
const HAIRLINE = '#e1e0d9'
const C_INDEX = '#2a78d6' // series color: satellite index (matches Dashboard)
const C_EIA = '#1baf7a' // series color: EIA ground truth (matches Dashboard)

const fmtMonth = (ts: number) =>
  new Date(ts).toLocaleDateString(undefined, { month: 'short', year: '2-digit' })

function StatTile({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="card px-5 py-4">
      <div className="text-[12px] font-medium text-ink-3">{label}</div>
      <div className="mt-1 text-[22px] font-semibold leading-none tracking-tight">{value}</div>
      {detail && <div className="mt-1.5 text-[12px] leading-snug text-ink-2">{detail}</div>}
    </div>
  )
}

function SectionHeader({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <div>
      <h2 className="text-[16px] font-semibold tracking-tight">{title}</h2>
      <p className="mt-0.5 max-w-3xl text-[12.5px] leading-relaxed text-ink-2">{subtitle}</p>
    </div>
  )
}

// ------------------------------------------------- synthetic accuracy chart

function ScatterTooltip({ active, payload }: { active?: boolean; payload?: { payload?: Record<string, number> }[] }) {
  if (!active || !payload?.length) return null
  const p = payload[0].payload as Record<string, number>
  if (!p) return null
  return (
    <div className="card px-3 py-2 text-[12px] shadow-sm">
      <div className="tabular-nums">
        true {p.x.toFixed(2)} → measured {p.y.toFixed(2)}
      </div>
      <div className="text-ink-3">
        sun {p.elev}° · r {p.r}px · noise {p.noise} · σ {p.sigma?.toFixed(2) ?? '—'}
      </div>
    </div>
  )
}

function TrueVsMeasured({ sweep }: { sweep: SyntheticSweep }) {
  const points = useMemo(
    () =>
      sweep.cases
        .filter((c) => !c.base.refused && c.base.fullness != null)
        .map((c) => ({
          x: c.fullness_true,
          y: c.base.fullness as number,
          elev: c.sun_elevation,
          r: c.radius_px,
          noise: c.noise_sigma,
          sigma: c.base.sigma ?? undefined,
        })),
    [sweep],
  )
  return (
    <section className="card p-5">
      <div className="mb-1 flex items-baseline gap-2">
        <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: C_INDEX }} />
        <h3 className="text-[13px] font-semibold">Recovered vs true fullness</h3>
        <span className="text-[12px] text-ink-3">
          {points.length} measured synthetic cases · diagonal = perfect recovery
        </span>
      </div>
      <div className="h-72">
        <ResponsiveContainer>
          <ComposedChart data={points} margin={{ top: 8, right: 8, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={HAIRLINE} strokeDasharray="2 4" />
            <XAxis
              dataKey="x"
              type="number"
              domain={[0, 1]}
              tickCount={6}
              tick={{ fill: INK3, fontSize: 11 }}
              axisLine={{ stroke: HAIRLINE }}
              tickLine={false}
              label={{ value: 'true fullness', position: 'insideBottom', offset: -2, fill: INK3, fontSize: 11 }}
            />
            <YAxis
              dataKey="y"
              type="number"
              domain={[0, 1]}
              tickCount={6}
              tick={{ fill: INK3, fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              width={36}
            />
            <ReferenceLine
              segment={[
                { x: 0, y: 0 },
                { x: 1, y: 1 },
              ]}
              stroke={INK3}
              strokeDasharray="4 4"
            />
            <Tooltip content={<ScatterTooltip />} cursor={{ stroke: INK3, strokeDasharray: '3 3' }} />
            <Scatter dataKey="y" fill={C_INDEX} fillOpacity={0.55} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}

function ByElevationTable({ sweep }: { sweep: SyntheticSweep }) {
  const rows = Object.entries(sweep.summary.base.by_elevation ?? {})
  if (!rows.length) return null
  return (
    <section className="card p-5">
      <h3 className="text-[13px] font-semibold">Where the physics gives up</h3>
      <p className="mt-0.5 text-[12px] text-ink-2">
        High sun shrinks the rim shadow below one pixel — the estimator must refuse there, not
        guess. This is the honest cause of the index's seasonal coverage gaps.
      </p>
      <table className="mt-3 w-full text-[12.5px] tabular-nums">
        <thead>
          <tr className="border-b border-hairline text-left text-[11.5px] text-ink-3">
            <th className="py-1.5 font-medium">Sun elevation</th>
            <th className="py-1.5 font-medium">Refusal rate</th>
            <th className="py-1.5 font-medium">MAE (measured)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([elev, r]) => (
            <tr key={elev} className="border-b border-hairline/60 last:border-0">
              <td className="py-1.5">{elev}°</td>
              <td className="py-1.5">{r.refusal_rate != null ? `${Math.round(r.refusal_rate * 100)}%` : '—'}</td>
              <td className="py-1.5">{r.mae != null ? r.mae.toFixed(3) : '— (all refused)'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}

// ------------------------------------------------------- enhancement section

function EnhancementSection({ sweep }: { sweep: SyntheticSweep }) {
  const [scenes, setScenes] = useState<SceneSummary[]>([])
  const [sceneId, setSceneId] = useState<number | null>(null)
  const [ab, setAb] = useState<AbCompare | null>(null)
  const [busy, setBusy] = useState(false)
  const [abError, setAbError] = useState('')

  useEffect(() => {
    api
      .farmScenes('cushing')
      .then((s) => {
        setScenes(s)
        // Default to the newest scene the physics can actually measure —
        // high-sun (summer) scenes have zero usable tanks by design.
        const measurable = [...s].reverse().find((sc) => sc.sun_elevation <= 45)
        if (s.length) setSceneId((measurable ?? s[s.length - 1]).id)
      })
      .catch(() => {})
  }, [])

  const runAb = async () => {
    if (sceneId == null || busy) return
    setBusy(true)
    setAb(null)
    setAbError('')
    try {
      setAb(await api.sceneAbCompare(sceneId))
    } catch (e) {
      setAbError(String(e))
    } finally {
      setBusy(false)
    }
  }

  const e = sweep.summary.enhancement
  // A representative mid-difficulty case for the image pair: mid fullness,
  // low-ish sun, medium noise.
  const sample = useMemo(
    () =>
      sweep.cases.find(
        (c) =>
          c.fullness_true === 0.45 && c.sun_elevation === 25 && c.radius_px === 5 && c.noise_sigma === 40,
      ) ?? sweep.cases[0],
    [sweep],
  )
  const helps = (e.mae_delta ?? 0) < -0.01
  const hurts = (e.mae_delta ?? 0) > 0.01

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile label="MAE without enhancement" value={e.mae_base?.toFixed(3) ?? '—'} detail="synthetic ground truth" />
        <StatTile label="MAE with enhancement" value={e.mae_enhanced?.toFixed(3) ?? '—'} detail={`${e.n_paired} paired cases`} />
        <StatTile
          label="Verdict"
          value={helps ? 'helps' : hurts ? 'hurts' : 'no difference'}
          detail={e.verdict}
        />
        <StatTile
          label="Enhanced better on"
          value={e.enhanced_better_frac != null ? `${Math.round(e.enhanced_better_frac * 100)}%` : '—'}
          detail="of paired cases (50% = coin flip)"
        />
      </div>

      <div className="grid grid-cols-2 gap-4">
        <section className="card p-5">
          <h3 className="text-[13px] font-semibold">Synthetic case, side by side</h3>
          <p className="mt-0.5 text-[12px] text-ink-2">
            True fullness {sample.fullness_true} · sun {sample.sun_elevation}° · noise σ{' '}
            {sample.noise_sigma}. Sharpening makes the crescent look crisper — the sweep numbers
            above say whether that ever became accuracy.
          </p>
          <div className="mt-3 grid grid-cols-2 gap-3">
            {[false, true].map((enh) => (
              <figure key={String(enh)}>
                <img
                  src={api.validationCaseImageUrl(sample.case_id, enh)}
                  alt={enh ? 'enhanced render' : 'raw render'}
                  className="w-full rounded-lg border border-hairline"
                  style={{ imageRendering: 'pixelated' }}
                />
                <figcaption className="mt-1 text-center text-[11.5px] text-ink-3">
                  {enh ? 'unsharp-enhanced' : 'raw 10 m/px'} · measured{' '}
                  {(enh ? sample.enhanced : sample.base).fullness ?? 'refused'}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        <section className="card p-5">
          <h3 className="text-[13px] font-semibold">Real scene, side by side</h3>
          <div className="mt-2 flex items-center gap-2">
            <select
              value={sceneId ?? ''}
              onChange={(ev) => setSceneId(Number(ev.target.value))}
              className="rounded-lg border border-hairline bg-surface px-3 py-1.5 text-[12.5px]"
            >
              {scenes.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.date} · sun {Math.round(s.sun_elevation)}°
                </option>
              ))}
            </select>
            <button
              onClick={runAb}
              disabled={busy || sceneId == null}
              className="rounded-lg bg-ink px-3 py-1.5 text-[12.5px] font-medium text-white transition-opacity hover:opacity-85 disabled:opacity-40"
            >
              {busy ? 'Measuring twice…' : 'Run A/B'}
            </button>
          </div>
          {sceneId != null && (
            <div className="mt-3 grid grid-cols-2 gap-3">
              {[false, true].map((enh) => (
                <figure key={String(enh)}>
                  <img
                    src={api.sceneImageUrl(sceneId, enh)}
                    alt={enh ? 'enhanced chip' : 'raw chip'}
                    className="max-h-44 w-full rounded-lg border border-hairline object-cover object-center"
                  />
                  <figcaption className="mt-1 text-center text-[11.5px] text-ink-3">
                    {enh ? 'unsharp-enhanced' : 'raw'}
                  </figcaption>
                </figure>
              ))}
            </div>
          )}
          {abError && <p className="mt-2 text-[12px] text-crit">{abError}</p>}
          {ab && (
            <div className="mt-3 rounded-lg bg-ink/[0.04] p-3 text-[12.5px] leading-relaxed">
              <span className="font-semibold tabular-nums">
                {ab.summary.usable_base} → {ab.summary.usable_enhanced}
              </span>{' '}
              usable tanks · mean |Δ fullness|{' '}
              <span className="font-semibold tabular-nums">
                {ab.summary.mean_abs_delta_fullness ?? '—'}
              </span>{' '}
              over {ab.summary.n_both_measured} tanks measured by both.
              <div className="mt-1 text-[11.5px] text-ink-3">{ab.summary.note}</div>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

// --------------------------------------------------------- EIA overlay chart

function EiaTooltip({ active, payload }: { active?: boolean; payload?: { payload?: Record<string, unknown> }[] }) {
  if (!active || !payload?.length) return null
  const p = payload[0].payload as { date?: string; index?: number; eia_kbbl?: number } | undefined
  if (!p) return null
  return (
    <div className="card px-3 py-2 text-[12px] shadow-sm">
      <div className="text-ink-3">{p.date}</div>
      <div className="tabular-nums">index {p.index?.toFixed(3)}</div>
      <div className="tabular-nums">EIA {p.eia_kbbl != null ? `${Math.round(p.eia_kbbl)} kbbl` : '—'}</div>
    </div>
  )
}

function EiaSection({ eia }: { eia: EiaOverlay }) {
  const data = useMemo(
    () =>
      (eia.overlay ?? []).map((p) => ({
        ...p,
        ts: new Date(p.date).getTime(),
      })),
    [eia],
  )
  if (eia.note) {
    return <div className="card p-5 text-[13px] text-ink-2">{eia.note}</div>
  }
  const [lo, hi] = eia.direction_ci95 ?? [0, 1]
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile label="Pearson r" value={eia.pearson_r?.toFixed(2) ?? '—'} detail={`${eia.aligned_pairs} aligned weeks`} />
        <StatTile
          label="Direction agreement"
          value={eia.direction_agreement != null ? `${Math.round(eia.direction_agreement * 100)}%` : '—'}
          detail={`95% CI ${Math.round(lo * 100)}–${Math.round(hi * 100)}% · n=${eia.direction_n}`}
        />
        <StatTile
          label="Meaningful?"
          value={lo > 0.5 ? 'yes' : 'not yet'}
          detail={eia.interpretation}
        />
        <StatTile label="Claim being tested" value="direction" detail="the index is relative by design — absolute barrels are out of scope" />
      </div>
      <section className="card p-5">
        <div className="mb-1 flex items-baseline gap-3">
          <h3 className="text-[13px] font-semibold">Satellite index vs EIA ground truth</h3>
          <span className="text-[12px] text-ink-3">both z-scored (unitless) — one shared axis</span>
          <span className="ml-auto flex items-center gap-3 text-[11.5px] text-ink-2">
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: C_INDEX }} />
              satellite index
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: C_EIA }} />
              EIA stocks
            </span>
          </span>
        </div>
        <div className="h-56">
          <ResponsiveContainer>
            <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
              <XAxis
                dataKey="ts"
                type="number"
                domain={['dataMin', 'dataMax']}
                tickFormatter={fmtMonth}
                tick={{ fill: INK3, fontSize: 11 }}
                axisLine={{ stroke: HAIRLINE }}
                tickLine={false}
                tickCount={7}
              />
              <YAxis tick={{ fill: INK3, fontSize: 11 }} axisLine={false} tickLine={false} width={36} />
              <ReferenceLine y={0} stroke={HAIRLINE} />
              <Tooltip content={<EiaTooltip />} cursor={{ stroke: INK3, strokeDasharray: '3 3' }} />
              <Line dataKey="index_z" stroke={C_INDEX} strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line dataKey="eia_z" stroke={C_EIA} strokeWidth={2} dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  )
}

// ------------------------------------------------------------- backtest view

function BacktestSection({ bt }: { bt: Backtest }) {
  if (bt.note) return <div className="card p-5 text-[13px] text-ink-2">{bt.note}</div>
  const horizons = Object.keys(bt.scores_actionable_only ?? {})
  return (
    <div className="space-y-4">
      <div className="card border-l-2 border-l-series-index p-4">
        <div className="text-[12px] font-semibold uppercase tracking-wide text-ink-3">Verdict</div>
        <p className="mt-1 text-[13.5px] leading-relaxed">{bt.verdict}</p>
        <p className="mt-1.5 text-[11.5px] text-ink-3">{bt.signal_definition}</p>
      </div>
      <section className="card p-5">
        <h3 className="text-[13px] font-semibold">
          Hit rates — {bt.n_actionable} actionable of {bt.n_signals} signals
        </h3>
        <table className="mt-3 w-full text-[12.5px] tabular-nums">
          <thead>
            <tr className="border-b border-hairline text-left text-[11.5px] text-ink-3">
              <th className="py-1.5 font-medium">Horizon</th>
              <th className="py-1.5 font-medium">n</th>
              <th className="py-1.5 font-medium">Hit rate</th>
              <th className="py-1.5 font-medium">95% CI</th>
              <th className="py-1.5 font-medium">Mean fwd return</th>
              <th className="py-1.5 font-medium">vs chance</th>
            </tr>
          </thead>
          <tbody>
            {horizons.map((h) => {
              const s = bt.scores_actionable_only![h]
              return (
                <tr key={h} className="border-b border-hairline/60 last:border-0">
                  <td className="py-1.5">{h}</td>
                  <td className="py-1.5">{s.n}</td>
                  <td className="py-1.5">{s.hit_rate != null ? `${Math.round(s.hit_rate * 100)}%` : '—'}</td>
                  <td className="py-1.5">
                    {Math.round(s.hit_rate_ci95[0] * 100)}–{Math.round(s.hit_rate_ci95[1] * 100)}%
                  </td>
                  <td className="py-1.5">{s.mean_fwd_return_pct != null ? `${s.mean_fwd_return_pct}%` : '—'}</td>
                  <td className="py-1.5">
                    {s.distinguishable_from_chance ? (
                      <span className="font-medium text-good">✓ distinguishable</span>
                    ) : (
                      <span className="text-ink-3">✗ coin flip</span>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
        <ul className="mt-3 list-disc space-y-1 pl-5 text-[11.5px] leading-relaxed text-ink-3">
          {(bt.caveats ?? []).map((c, i) => (
            <li key={i}>{c}</li>
          ))}
        </ul>
      </section>
    </div>
  )
}

// ------------------------------------------------------------------- page

export default function Validation() {
  const [sweep, setSweep] = useState<SyntheticSweep | null>(null)
  const [eia, setEia] = useState<EiaOverlay | null>(null)
  const [bt, setBt] = useState<Backtest | null>(null)
  const [errors, setErrors] = useState<Record<string, string>>({})

  useEffect(() => {
    api.validationSynthetic().then(setSweep).catch((e) => setErrors((p) => ({ ...p, sweep: String(e) })))
    api.validationEia('cushing').then(setEia).catch((e) => setErrors((p) => ({ ...p, eia: String(e) })))
    api.backtest('cushing').then(setBt).catch((e) => setErrors((p) => ({ ...p, bt: String(e) })))
  }, [])

  const base = sweep?.summary.base

  return (
    <div className="space-y-10">
      <div>
        <h1 className="text-[22px] font-semibold tracking-tight">Validation</h1>
        <p className="mt-1 max-w-3xl text-[13px] leading-relaxed text-ink-2">
          No public per-tank ground truth exists, so accuracy has to be earned two other ways:
          synthetic tanks where the truth is exact, and the EIA's published inventory where the
          truth is official. Every number below is recomputed from the current code — nothing here
          is a claim.
        </p>
      </div>

      <section className="space-y-4">
        <SectionHeader
          title="1 · Synthetic ground truth"
          subtitle="The forward renderer draws tanks with exactly known fill across sun elevation, size and sensor noise; the estimator must recover them, refuse where the physics says there is nothing to measure, and report an error bar that covers its actual errors."
        />
        {errors.sweep && <div className="card border-crit/30 p-4 text-[13px] text-crit">{errors.sweep}</div>}
        {!sweep && !errors.sweep && <div className="card p-6 text-[13px] text-ink-2">Running sweep…</div>}
        {sweep && base && (
          <>
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
              <StatTile label="MAE" value={base.mae?.toFixed(3) ?? '—'} detail={`${base.n_measured} of ${base.n_cases} cases measured`} />
              <StatTile label="Bias" value={base.bias != null ? (base.bias > 0 ? '+' : '') + base.bias.toFixed(3) : '—'} detail="mean signed error" />
              <StatTile
                label="Refusal alignment"
                value={base.refusal_alignment != null ? `${Math.round(base.refusal_alignment * 100)}%` : '—'}
                detail="share of cases where refusal matches the physics gate (target 100%)"
              />
              <StatTile
                label="σ coverage"
                value={base.sigma_coverage_1s != null ? `${Math.round(base.sigma_coverage_1s * 100)}% / ${Math.round((base.sigma_coverage_2s ?? 0) * 100)}%` : '—'}
                detail="errors within ±1σ / ±2σ (target ≈ 68% / 95%)"
              />
            </div>
            <div className="grid grid-cols-[1fr_360px] gap-4">
              <TrueVsMeasured sweep={sweep} />
              <ByElevationTable sweep={sweep} />
            </div>
          </>
        )}
      </section>

      <section className="space-y-4">
        <SectionHeader
          title="2 · Does image enhancement help?"
          subtitle="Unsharp masking cannot create information at 10 m/px — but whether it helps or hurts the shadow unmixing was an open question. The toggle exists so the answer comes from paired evidence, not an assumption."
        />
        {sweep && <EnhancementSection sweep={sweep} />}
      </section>

      <section className="space-y-4">
        <SectionHeader
          title="3 · EIA ground truth"
          subtitle="The farm aggregate against the EIA's official weekly Cushing inventory. The index is relative, so correlation and week-over-week direction are the testable claims."
        />
        {errors.eia && <div className="card border-crit/30 p-4 text-[13px] text-crit">{errors.eia}</div>}
        {!eia && !errors.eia && <div className="card p-6 text-[13px] text-ink-2">Loading EIA comparison…</div>}
        {eia && <EiaSection eia={eia} />}
      </section>

      <section className="space-y-4">
        <SectionHeader
          title="4 · Backtest — honest by construction"
          subtitle="Do the index's inventory-trend calls predict subsequent WTI moves? Expected answer at this resolution and sample size: weak or none. The harness is the deliverable; the verdict is whatever the data says."
        />
        {errors.bt && <div className="card border-crit/30 p-4 text-[13px] text-crit">{errors.bt}</div>}
        {!bt && !errors.bt && <div className="card p-6 text-[13px] text-ink-2">Running backtest…</div>}
        {bt && <BacktestSection bt={bt} />}
      </section>
    </div>
  )
}
