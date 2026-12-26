import { useState } from 'react'
import { signed } from '../format'

type Row = { name: string; points: { label: string; value: number }[]; mean: number; low: number | null; high: number | null }

const W = 880, LEFT = 150, RIGHT = 24, ROW = 56, TOP = 22

/** Gains in percentage points: one dot for each seed, a bar for the confidence interval, a tick for the mean. */
export function IntervalChart({ rows, needed, note }: { rows: Row[]; needed: number; note: string }) {
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null)
  const values = rows.flatMap((r) => [...r.points.map((p) => p.value), r.low ?? 0, r.high ?? 0, r.mean]).concat(0, needed)
  const reach = Math.max(Math.ceil(Math.max(...values.map(Math.abs)) * 1.15 * 2) / 2, 1)
  const x = (v: number) => LEFT + ((v + reach) / (2 * reach)) * (W - LEFT - RIGHT)
  const step = reach > 4 ? 2 : reach > 1.5 ? 1 : 0.5
  const ticks = Array.from({ length: Math.floor(reach / step) * 2 + 1 }, (_, i) => (i - Math.floor(reach / step)) * step)
  const height = TOP + rows.length * ROW + 26
  return (
    <figure className="relative overflow-x-auto p-4">
      <svg viewBox={`0 0 ${W} ${height}`} className="w-full max-w-[880px] min-w-[600px]" role="group" aria-label={note}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={TOP} y2={height - 26} stroke="var(--line)" strokeWidth={t === 0 ? 2 : 1} />
            <text x={x(t)} y={height - 8} textAnchor="middle" fontSize={12} fill="var(--ink-2)">{t === 0 ? '0' : signed(t, step < 1 ? 1 : 0)}</text>
          </g>
        ))}
        <line x1={x(needed)} x2={x(needed)} y1={TOP} y2={height - 26} stroke="var(--ink-2)" strokeDasharray="4 4" />
        <text x={x(needed) + 6} y={14} fontSize={12} fill="var(--ink-2)">cần {signed(needed, 1)}</text>
        {rows.map((r, i) => {
          const y = TOP + i * ROW + ROW / 2
          return (
            <g key={r.name}>
              <text x={0} y={y + 4} fontSize={13} fill="var(--ink)">{r.name}</text>
              {r.low !== null && r.high !== null && <rect x={x(r.low)} width={x(r.high) - x(r.low)} y={y - 5} height={10} rx={4} fill="var(--bar)" opacity={0.28} />}
              <line x1={x(r.mean)} x2={x(r.mean)} y1={y - 11} y2={y + 11} stroke="var(--ink)" strokeWidth={2} />
              {r.points.map((p) => (
                <g key={p.label} tabIndex={0} role="img" aria-label={`${r.name}, ${p.label}: ${signed(p.value)} điểm`}
                  onMouseEnter={() => setTip({ x: x(p.value), y, text: `${p.label}: ${signed(p.value)} điểm` })} onMouseLeave={() => setTip(null)}
                  onFocus={() => setTip({ x: x(p.value), y, text: `${p.label}: ${signed(p.value)} điểm` })} onBlur={() => setTip(null)}>
                  <circle cx={x(p.value)} cy={y} r={14} fill="transparent" />
                  <circle cx={x(p.value)} cy={y} r={5} fill="var(--bar)" stroke="var(--surface)" strokeWidth={2} />
                </g>
              ))}
            </g>
          )
        })}
        {tip && (
          <g pointerEvents="none" transform={`translate(${Math.min(Math.max(tip.x, LEFT + 70), W - 80)} ${tip.y - 34})`}>
            <rect x={-74} y={-13} width={148} height={24} rx={5} fill="var(--ink)" />
            <text textAnchor="middle" y={4} fontSize={12} fill="var(--surface)">{tip.text}</text>
          </g>
        )}
      </svg>
      <figcaption className="mt-1 text-sm text-ink-2">
        Chấm là từng seed, vạch đứng là trung bình, dải mờ là khoảng tin cậy. Trục ngang là thay đổi mAP50 theo điểm phần trăm
      </figcaption>
    </figure>
  )
}
