import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../lib/api'
import type { Detection, ReviewItem, SceneDetections } from '../lib/api'

const VIEW_W = 640
const VIEW_H = 440

type Box = { x: number; y: number; w: number; h: number }

export default function Review() {
  const [queue, setQueue] = useState<ReviewItem[]>([])
  const [selected, setSelected] = useState<ReviewItem | null>(null)
  const [scene, setScene] = useState<SceneDetections | null>(null)
  const [zoomFit, setZoomFit] = useState(false)
  const [enhanced, setEnhanced] = useState(false)
  const [adjusting, setAdjusting] = useState(false)
  const [box, setBox] = useState<Box | null>(null)
  const [busy, setBusy] = useState(false)
  const [exportResult, setExportResult] = useState('')
  const dragRef = useRef<{ mode: 'move' | 'resize'; startX: number; startY: number; box: Box } | null>(null)

  const refresh = useCallback(async () => {
    const q = await api.reviewQueue()
    setQueue(q)
    setSelected((prev) => q.find((i) => i.detection_id === prev?.detection_id) ?? q[0] ?? null)
  }, [])

  useEffect(() => {
    refresh().catch(() => {})
  }, [refresh])

  useEffect(() => {
    setScene(null)
    setAdjusting(false)
    if (!selected) return
    api.sceneDetections(selected.scene_id).then(setScene).catch(() => {})
    setBox({ x: selected.x, y: selected.y, w: selected.w, h: selected.h })
  }, [selected])

  const detection: Detection | undefined = useMemo(
    () => scene?.detections.find((d) => d.id === selected?.detection_id),
    [scene, selected],
  )

  // Viewport transform: chip pixel space -> screen. Zoomed to the flagged tank
  // by default (boxes are ~8 px on a 10 m/px chip), or fit-to-scene.
  const k = useMemo(() => {
    if (!scene || !box) return 1
    if (zoomFit) return Math.min(VIEW_W / scene.scene.width, VIEW_H / scene.scene.height)
    return Math.min(VIEW_W / (box.w * 6), VIEW_H / (box.h * 6), 14)
  }, [scene, box, zoomFit])

  const offset = useMemo(() => {
    if (!scene || !box) return { x: 0, y: 0 }
    if (zoomFit) return { x: 0, y: 0 }
    const cx = box.x + box.w / 2
    const cy = box.y + box.h / 2
    return { x: VIEW_W / 2 - cx * k, y: VIEW_H / 2 - cy * k }
  }, [scene, box, k, zoomFit])

  const act = async (action: 'confirm' | 'reject' | 'adjust') => {
    if (!selected || busy) return
    setBusy(true)
    try {
      await api.review(
        selected.detection_id,
        action === 'adjust' && box ? { action, ...box } : { action },
      )
      setAdjusting(false)
      await refresh()
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement) return
      if (e.key === 'c') act('confirm')
      if (e.key === 'r') act('reject')
      if (e.key === 'a') setAdjusting((v) => !v)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, box, busy])

  const onPointerDown = (mode: 'move' | 'resize') => (e: React.PointerEvent) => {
    if (!adjusting || !box) return
    e.preventDefault()
    e.stopPropagation()
    ;(e.target as HTMLElement).setPointerCapture(e.pointerId)
    dragRef.current = { mode, startX: e.clientX, startY: e.clientY, box: { ...box } }
  }
  const onPointerMove = (e: React.PointerEvent) => {
    const drag = dragRef.current
    if (!drag || !box) return
    const dx = (e.clientX - drag.startX) / k
    const dy = (e.clientY - drag.startY) / k
    if (drag.mode === 'move') {
      setBox({ ...drag.box, x: drag.box.x + dx, y: drag.box.y + dy })
    } else {
      setBox({ ...drag.box, w: Math.max(2, drag.box.w + dx), h: Math.max(2, drag.box.h + dy) })
    }
  }
  const onPointerUp = () => {
    dragRef.current = null
  }

  const doExport = async () => {
    const r = await api.exportLabels()
    setExportResult(`exported ${r.images} images / ${r.boxes} boxes → ${r.export_dir}`)
  }

  return (
    <div className="grid grid-cols-[300px_1fr] gap-6">
      <aside className="space-y-4">
        <div className="card divide-y divide-hairline">
          <div className="px-4 py-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[13px] font-semibold">Review queue</h2>
              <span className="rounded-full bg-warn/15 px-2 py-0.5 text-[11px] font-semibold text-amber-700">
                {queue.length}
              </span>
            </div>
            <p className="mt-1 text-[11px] leading-snug text-ink-3">
              Least-confident first — the top item is where a correction teaches the model the
              most, not just the newest flag.
            </p>
          </div>
          {queue.length === 0 && (
            <div className="p-4 text-[12.5px] leading-relaxed text-ink-3">
              Nothing to review. Detections queue up when shadow geometry looks wrong, when the
              agent flags a scene, or when a measurement's confidence is low.
            </div>
          )}
          {queue.map((item) => (
            <button
              key={item.detection_id}
              onClick={() => setSelected(item)}
              className={`block w-full px-4 py-3 text-left transition-colors hover:bg-ink/[0.03] ${
                item.detection_id === selected?.detection_id ? 'bg-ink/[0.04]' : ''
              }`}
            >
              <div className="flex items-center gap-2 text-[12.5px] font-medium">
                <span
                  className={`inline-block h-2 w-2 rounded-full ${
                    item.status === 'flagged' ? 'bg-crit' : 'bg-warn'
                  }`}
                />
                {item.farm_id} · {item.date}
                <span className="ml-auto rounded bg-ink/5 px-1.5 py-0.5 text-[10.5px] font-semibold tabular-nums text-ink-2">
                  p={item.priority.toFixed(2)}
                </span>
              </div>
              <div className="mt-1 flex flex-wrap gap-1">
                {item.priority_reasons.map((r) => (
                  <span key={r} className="rounded bg-warn/10 px-1.5 py-0.5 text-[10.5px] text-amber-800">
                    {r}
                  </span>
                ))}
                {item.priority_reasons.length === 0 && (
                  <span className="text-[10.5px] text-ink-3">low confidence</span>
                )}
              </div>
            </button>
          ))}
        </div>

        <div className="card space-y-2 p-4">
          <h3 className="text-[13px] font-semibold">Feed corrections to training</h3>
          <p className="text-[12px] leading-relaxed text-ink-2">
            Confirmed, rejected and adjusted boxes become the next detector's labels.
          </p>
          <button
            onClick={doExport}
            className="w-full rounded-lg border border-hairline py-2 text-[12.5px] font-medium transition-colors hover:bg-ink/5"
          >
            Export YOLO dataset
          </button>
          {exportResult && <p className="text-[11.5px] text-good">{exportResult}</p>}
        </div>
      </aside>

      <section className="min-w-0 space-y-4">
        {!selected || !scene || !box ? (
          <div className="card p-10 text-center text-[13.5px] text-ink-2">
            {queue.length === 0 ? 'Review queue is empty.' : 'Loading scene…'}
          </div>
        ) : (
          <>
            <div className="flex items-center gap-2">
              <button
                onClick={() => act('confirm')}
                disabled={busy}
                className="rounded-lg bg-good px-4 py-2 text-[13px] font-medium text-white transition-opacity hover:opacity-85 disabled:opacity-40"
              >
                Confirm <kbd className="ml-1 opacity-70">c</kbd>
              </button>
              <button
                onClick={() => act('reject')}
                disabled={busy}
                className="rounded-lg bg-crit px-4 py-2 text-[13px] font-medium text-white transition-opacity hover:opacity-85 disabled:opacity-40"
              >
                Reject <kbd className="ml-1 opacity-70">r</kbd>
              </button>
              {adjusting ? (
                <>
                  <button
                    onClick={() => act('adjust')}
                    disabled={busy}
                    className="rounded-lg bg-series-index px-4 py-2 text-[13px] font-medium text-white transition-opacity hover:opacity-85"
                  >
                    Save adjusted box
                  </button>
                  <button
                    onClick={() => {
                      setAdjusting(false)
                      setBox({ x: selected.x, y: selected.y, w: selected.w, h: selected.h })
                    }}
                    className="rounded-lg border border-hairline px-4 py-2 text-[13px] font-medium"
                  >
                    Cancel
                  </button>
                </>
              ) : (
                <button
                  onClick={() => setAdjusting(true)}
                  className="rounded-lg border border-hairline px-4 py-2 text-[13px] font-medium transition-colors hover:bg-ink/5"
                >
                  Adjust box <kbd className="ml-1 text-ink-3">a</kbd>
                </button>
              )}
              <button
                onClick={() => setEnhanced((v) => !v)}
                className={`ml-auto rounded-lg border px-4 py-2 text-[13px] font-medium transition-colors ${
                  enhanced ? 'border-series-index bg-series-index/10 text-series-index' : 'border-hairline hover:bg-ink/5'
                }`}
                title="Unsharp-enhanced view — display only; see Validation for whether it helps accuracy"
              >
                {enhanced ? 'Enhanced ✓' : 'Enhance'}
              </button>
              <button
                onClick={() => setZoomFit((v) => !v)}
                className="rounded-lg border border-hairline px-4 py-2 text-[13px] font-medium transition-colors hover:bg-ink/5"
              >
                {zoomFit ? 'Zoom to tank' : 'Fit scene'}
              </button>
            </div>

            <div
              className="card relative overflow-hidden"
              style={{ width: VIEW_W + 2, height: VIEW_H + 2 }}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
            >
              <div
                className="absolute left-0 top-0"
                style={{
                  width: scene.scene.width,
                  height: scene.scene.height,
                  transform: `translate(${offset.x}px, ${offset.y}px) scale(${k})`,
                  transformOrigin: '0 0',
                }}
              >
                <img
                  src={api.sceneImageUrl(scene.scene.id, enhanced)}
                  width={scene.scene.width}
                  height={scene.scene.height}
                  className="block select-none"
                  style={{ imageRendering: k > 2 ? 'pixelated' : 'auto' }}
                  draggable={false}
                  alt={`Sentinel-2 chip ${scene.scene.date}`}
                />
                {scene.detections.map((d) => {
                  const isSel = d.id === selected.detection_id
                  const b = isSel ? box : d
                  return (
                    <div
                      key={d.id}
                      onPointerDown={isSel ? onPointerDown('move') : undefined}
                      className={isSel && adjusting ? 'cursor-move' : ''}
                      style={{
                        position: 'absolute',
                        left: b.x,
                        top: b.y,
                        width: b.w,
                        height: b.h,
                        border: `${(isSel ? 2 : 1) / k}px solid ${
                          isSel ? '#fab219' : d.status === 'flagged' ? '#d03b3b' : '#2a78d6'
                        }`,
                        borderRadius: 2 / k,
                        boxShadow: isSel ? `0 0 0 ${1 / k}px rgba(0,0,0,0.5)` : undefined,
                      }}
                    >
                      {isSel && adjusting && (
                        <div
                          onPointerDown={onPointerDown('resize')}
                          className="cursor-nwse-resize"
                          style={{
                            position: 'absolute',
                            right: -5 / k,
                            bottom: -5 / k,
                            width: 10 / k,
                            height: 10 / k,
                            background: '#fab219',
                            borderRadius: 2 / k,
                          }}
                        />
                      )}
                    </div>
                  )
                })}
              </div>
              <span className="absolute bottom-2 left-2 rounded bg-ink/70 px-2 py-0.5 text-[11px] text-white">
                {scene.scene.farm_id} · {scene.scene.date} · sun {Math.round(scene.scene.sun_elevation)}°
                el / {Math.round(scene.scene.sun_azimuth)}° az
              </span>
            </div>

            {detection?.measurement && (
              <div className="card grid grid-cols-5 divide-x divide-hairline">
                {[
                  ['Fullness', detection.measurement.fullness?.toFixed(3) ?? 'unusable'],
                  [
                    '± 1σ',
                    detection.measurement.fullness_sigma != null
                      ? detection.measurement.fullness_sigma.toFixed(3)
                      : '—',
                  ],
                  ['Quality weight', detection.measurement.quality.toFixed(2)],
                  ['Shadow area', `${detection.measurement.crescent_px} px`],
                  ['Issues', detection.measurement.issues || 'none'],
                ].map(([label, value]) => (
                  <div key={label} className="px-4 py-3">
                    <div className="text-[11px] font-medium text-ink-3">{label}</div>
                    <div className="mt-0.5 text-[14px] font-semibold">{value}</div>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </section>
    </div>
  )
}
