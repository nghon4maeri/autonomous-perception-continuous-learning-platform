import { useState } from 'react'
import { signed } from '../format'
import { t } from '../i18n'

type Row = { name: string; points: { label: string; value: number }[]; mean: number; low: number | null; high: number | null }

const W = 460, SIDE = 20, ROW = 72, TOP = 24, FOOT = 26

/** Gains in percentage points: one dot for each seed, a bar for the confidence interval, a tick for the mean. */
export function IntervalChart({ rows, needed, note }: { rows: Row[]; needed: number; note: string }) {
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null)
  const say = t()
  const values = rows.flatMap((r) => [...r.points.map((p) => p.value), r.low ?? 0, r.high ?? 0, r.mean]).concat(0, needed)
  const reach = Math.max(Math.ceil(Math.max(...values.map(Math.abs)) * 1.15 * 2) / 2, 1)
  const x = (v: number) => SIDE + ((v + reach) / (2 * reach)) * (W - 2 * SIDE)
  const step = reach > 4 ? 2 : reach > 1.5 ? 1 : 0.5
  const ticks = Array.from({ length: Math.floor(reach / step) * 2 + 1 }, (_, i) => (i - Math.floor(reach / step)) * step)
  const height = TOP + rows.length * ROW + FOOT
  return (
    <figure className="relative p-3">
      <svg viewBox={`0 0 ${W} ${height}`} className="w-full" role="group" aria-label={note}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={x(v)} x2={x(v)} y1={TOP} y2={height - FOOT} stroke="var(--line)" strokeWidth={v === 0 ? 2 : 1} />
            <text x={x(v)} y={height - 8} textAnchor="middle" fontSize={12} fill="var(--ink-2)">{v === 0 ? '0' : signed(v, step < 1 ? 1 : 0)}</text>
          </g>
        ))}
        <line x1={x(needed)} x2={x(needed)} y1={TOP} y2={height - FOOT} stroke="var(--ink-2)" strokeDasharray="4 4" />
        <text x={x(needed)} y={14} textAnchor="middle" fontSize={12} fill="var(--ink-2)">{say.gate.need(signed(needed, 1))}</text>
        {rows.map((r, i) => {
          const y = TOP + i * ROW + 46
          return (
            <g key={r.name}>
              <text x={SIDE} y={TOP + i * ROW + 18} fontSize={13} fill="var(--ink)" stroke="var(--surface)" strokeWidth={4} paintOrder="stroke">{r.name}</text>
              {r.low !== null && r.high !== null && <rect x={x(r.low)} width={x(r.high) - x(r.low)} y={y - 6} height={12} rx={4} fill="var(--bar)" opacity={0.28} />}
              <line x1={x(r.mean)} x2={x(r.mean)} y1={y - 12} y2={y + 12} stroke="var(--ink)" strokeWidth={2} />
              {r.points.map((p) => {
                const text = `${p.label}: ${say.points(signed(p.value))}`
                const show = () => setTip({ x: x(p.value), y, text })
                return (
                  <g key={p.label} tabIndex={0} role="img" aria-label={`${r.name}, ${text}`} onMouseEnter={show} onMouseLeave={() => setTip(null)} onFocus={show} onBlur={() => setTip(null)}>
                    <circle cx={x(p.value)} cy={y} r={14} fill="transparent" />
                    <circle cx={x(p.value)} cy={y} r={6} fill="var(--bar)" stroke="var(--surface)" strokeWidth={2} />
                  </g>
                )
              })}
            </g>
          )
        })}
        {tip && (
          <g pointerEvents="none" transform={`translate(${Math.min(Math.max(tip.x, 84), W - 84)} ${tip.y - 34})`}>
            <rect x={-80} y={-13} width={160} height={24} rx={5} fill="var(--ink)" />
            <text textAnchor="middle" y={4} fontSize={12} fill="var(--surface)">{tip.text}</text>
          </g>
        )}
      </svg>
      <figcaption className="mt-2 text-[13px] text-ink-2">{say.gate.chartNote}</figcaption>
    </figure>
  )
}
