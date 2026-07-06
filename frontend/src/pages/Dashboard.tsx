import { useEffect, useMemo, useState } from 'react'
import {
  Area,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../lib/api'
import type { Correlation, EiaSeries, FarmSummary, IndexPoint, PriceSeries } from '../lib/api'

const INK3 = '#898781'
const HAIRLINE = '#e1e0d9'

const fmtMonth = (ts: number) =>
  new Date(ts).toLocaleDateString(undefined, { month: 'short', year: '2-digit' })
const fmtDay = (ts: number) =>
  new Date(ts).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })

function ChartTooltip({
  active,
  payload,
  label,
  format,
}: {
  active?: boolean
  payload?: { name: string; value: number | number[] }[]
  label?: number
  format: (v: number) => string
}) {
  if (!active || !payload?.length || label == null) return null
  const point = payload.find((p) => typeof p.value === 'number')
  if (!point) return null
  return (
    <div className="card px-3 py-2 text-[12px] shadow-sm">
      <div className="text-ink-3">{fmtDay(label)}</div>
      <div className="font-semibold tabular-nums">{format(point.value as number)}</div>
    </div>
  )
}

/** One single-series panel. Panels stack and share the x-domain — never a
 *  dual-axis chart: the panel title names its series (no legend needed). */
function ChartPanel({
  title,
  subtitle,
  color,
  data,
  dataKey,
  domain,
  band,
  format,
  yDomain,
}: {
  title: string
  subtitle?: string
  color: string
  data: Record<string, unknown>[]
  dataKey: string
  domain: [number, number]
  band?: string
  format: (v: number) => string
  yDomain?: [number | string, number | string]
}) {
  return (
    <section className="card p-5">
      <div className="mb-1 flex items-baseline gap-2">
        <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: color }} />
        <h3 className="text-[13px] font-semibold">{title}</h3>
        {subtitle && <span className="text-[12px] text-ink-3">{subtitle}</span>}
      </div>
      <div className="h-44">
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            <XAxis
              dataKey="ts"
              type="number"
              domain={domain}
              tickFormatter={fmtMonth}
              tick={{ fill: INK3, fontSize: 11 }}
              axisLine={{ stroke: HAIRLINE }}
              tickLine={false}
              tickCount={7}
            />
            <YAxis
              tick={{ fill: INK3, fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              width={44}
              domain={yDomain ?? ['auto', 'auto']}
              tickFormatter={(v: number) => format(v)}
            />
            {band && (
              <Area
                dataKey={band}
                stroke="none"
                fill={color}
                fillOpacity={0.14}
                isAnimationActive={false}
              />
            )}
            <Tooltip
              content={<ChartTooltip format={format} />}
              cursor={{ stroke: INK3, strokeDasharray: '3 3' }}
            />
            <Line
              dataKey={dataKey}
              stroke={color}
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 0 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}

function StatTile({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="card px-5 py-4">
      <div className="text-[12px] font-medium text-ink-3">{label}</div>
      <div className="mt-1 text-[26px] font-semibold leading-none tracking-tight">{value}</div>
      {detail && <div className="mt-1.5 text-[12px] text-ink-2">{detail}</div>}
    </div>
  )
}

export default function Dashboard() {
  const [farms, setFarms] = useState<FarmSummary[]>([])
  const [farmId, setFarmId] = useState('cushing')
  const [index, setIndex] = useState<IndexPoint[]>([])
  const [eia, setEia] = useState<EiaSeries | null>(null)
  const [prices, setPrices] = useState<PriceSeries | null>(null)
  const [corr, setCorr] = useState<Correlation | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    api.farms().then(setFarms).catch((e) => setError(String(e)))
  }, [])

  useEffect(() => {
    setIndex([])
    setEia(null)
    setPrices(null)
    setCorr(null)
    api
      .farmIndex(farmId)
      .then((series) => {
        setIndex(series)
        if (!series.length) return
        const start = series[0].date
        const end = series[series.length - 1].date
        api.prices(start, end).then(setPrices).catch(() => {})
        if (farmId === 'cushing') {
          api.eia(start, end).then(setEia).catch(() => {})
          api.correlation(farmId).then(setCorr).catch(() => {})
        }
      })
      .catch((e) => setError(String(e)))
  }, [farmId])

  const farm = farms.find((f) => f.id === farmId)

  const indexData = useMemo(
    () =>
      index.map((p) => ({
        ts: new Date(p.date).getTime(),
        value: p.value,
        band: [p.ci_low, p.ci_high],
        n_tanks: p.n_tanks,
      })),
    [index],
  )
  const domain = useMemo<[number, number]>(() => {
    if (!indexData.length) return [0, 1]
    return [indexData[0].ts, indexData[indexData.length - 1].ts]
  }, [indexData])

  const eiaData = useMemo(
    () => (eia?.points ?? []).map((p) => ({ ts: new Date(p.date).getTime(), kbbl: p.kbbl })),
    [eia],
  )
  const priceData = useMemo(
    () =>
      (prices?.weekly_closes ?? prices?.points ?? []).map((p) => ({
        ts: new Date(p.date).getTime(),
        close: p.close,
      })),
    [prices],
  )

  const latest = farm?.latest_index

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-[22px] font-semibold tracking-tight">Dashboard</h1>
        <div className="flex rounded-full border border-hairline bg-surface p-0.5">
          {farms.map((f) => (
            <button
              key={f.id}
              onClick={() => setFarmId(f.id)}
              className={`rounded-full px-4 py-1.5 text-[13px] font-medium transition-colors ${
                f.id === farmId ? 'bg-ink text-white' : 'text-ink-2 hover:bg-ink/5'
              }`}
            >
              {f.name.split(',')[0]}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="card border-crit/30 p-4 text-[13px] text-crit">{error}</div>}

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile
          label="Fullness index"
          value={latest ? latest.value.toFixed(3) : '—'}
          detail={
            latest
              ? `95% CI ${latest.ci_low.toFixed(2)}–${latest.ci_high.toFixed(2)} · ${latest.date}`
              : 'no measurable scenes yet'
          }
        />
        <StatTile
          label="EIA agreement"
          value={corr?.pearson_r != null ? `r = ${corr.pearson_r.toFixed(2)}` : '—'}
          detail={corr?.interpretation ?? corr?.note ?? 'Cushing only'}
        />
        <StatTile
          label="Tanks tracked"
          value={farm ? String(farm.n_tanks) : '—'}
          detail={latest ? `${latest.n_tanks} usable in latest scene` : undefined}
        />
        <StatTile label="Scenes ingested" value={farm ? String(farm.n_scenes) : '—'} detail="cloud-filtered, weekly" />
      </div>

      {index.length === 0 ? (
        <div className="card p-8 text-center text-[13px] leading-6 text-ink-2">
          No index data for this farm yet. Populate it from the backend:
          <pre className="mx-auto mt-3 w-fit rounded-lg bg-ink/5 px-4 py-3 text-left text-[12px] leading-5">
            {`uv run python cli.py bootstrap-tanks --farm ${farmId}\nuv run python cli.py ingest --farm ${farmId} --months 18\nuv run python cli.py measure --farm ${farmId}`}
          </pre>
        </div>
      ) : (
        <div className="space-y-4">
          <ChartPanel
            title="Satellite fullness index"
            subtitle="farm-level aggregate · shaded = 95% bootstrap CI"
            color="#2a78d6"
            data={indexData}
            dataKey="value"
            band="band"
            domain={domain}
            format={(v) => v.toFixed(2)}
            yDomain={[0, 1]}
          />
          {eiaData.length > 0 && (
            <ChartPanel
              title="EIA Cushing stocks"
              subtitle="official weekly ground truth · thousand barrels"
              color="#1baf7a"
              data={eiaData}
              dataKey="kbbl"
              domain={domain}
              format={(v) => `${Math.round(v / 1000)}M`}
            />
          )}
          {priceData.length > 0 && (
            <ChartPanel
              title="WTI front-month"
              subtitle="USD per barrel"
              color="#4a3aa7"
              data={priceData}
              dataKey="close"
              domain={domain}
              format={(v) => `$${Math.round(v)}`}
            />
          )}
        </div>
      )}
    </div>
  )
}
