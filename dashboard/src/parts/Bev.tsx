import { useEffect, useRef, useState } from 'react'
import type { Frame } from '../api'
import { colour, label, number } from '../format'
import { t } from '../i18n'

const FRONT = 70, BACK = 6, SIDE = 32
const RINGS = [10, 20, 30, 40, 50, 60]
const RAY = (24 * Math.PI) / 180 // the distances stand on this ray, beside the lanes

type Props = { frame: Frame; compare?: boolean; active: string | null; onHover: (id: string | null) => void; onPin: (id: string) => void }

/** The labelled objects from above. Ego frame: X forward is up, Y left is left. A wrong frame shows at once: cars beside the road. */
export function Bev({ frame, compare, active, onHover, onPin }: Props) {
  const objects = frame.objects.filter((o) => o.box3d && o.box3d.x < FRONT + 3 && Math.abs(o.box3d.y) < SIDE + 3)
  const half = frame.focal ? Math.atan(frame.width / 2 / frame.focal) : null
  const far = FRONT + BACK
  // The drawing gets smaller in a low window, its words do not: 11 px, and then only every second distance.
  const drawing = useRef<SVGSVGElement>(null)
  const [metre, setMetre] = useState(5) // px
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => { if (e?.contentRect.width) setMetre(Math.min(e.contentRect.width / (2 * SIDE), e.contentRect.height / far)) })
    watch.observe(drawing.current!)
    return () => watch.disconnect()
  }, [far])
  const words = 11 / metre
  return (
    <svg ref={drawing} viewBox={`${-SIDE} ${-FRONT} ${2 * SIDE} ${FRONT + BACK}`} className="min-h-0 w-full" role="group" aria-label={t().frames.above(objects.length)}>
      {half && <path d={`M0 0 L${-Math.tan(half) * far} ${-far} L${Math.tan(half) * far} ${-far} Z`} fill="var(--sunken)" />}
      {RINGS.map((d) => <circle key={d} r={d} fill="none" stroke="var(--grid)" strokeWidth={0.15} />)}
      <rect x={-0.9} y={-2.4} width={1.8} height={4.8} rx={0.5} fill="var(--ink)" />
      {objects.map((o) => {
        const b = o.box3d!
        const on = active === o.track_id
        const missed = compare && o.found === false
        return (
          <g key={o.track_id} transform={`translate(${-b.y} ${-b.x}) rotate(${(-b.yaw * 180) / Math.PI})`} tabIndex={0} role="button" className="own-focus cursor-pointer"
            aria-label={`${label(o.class)} ${o.track_id}, ${t().frames.away(number(Math.hypot(b.x, b.y), 1))}${missed ? `, ${t().frames.notFound}` : ''}`}
            onMouseEnter={() => onHover(o.track_id)} onMouseLeave={() => onHover(null)} onFocus={() => onHover(o.track_id)} onBlur={() => onHover(null)}
            onClick={() => onPin(o.track_id)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onPin(o.track_id) } }}>
            <rect x={-b.width / 2 - 1} y={-b.length / 2 - 1} width={b.width + 2} height={b.length + 2} fill="transparent" stroke={missed ? 'var(--bad)' : 'none'} strokeWidth={0.4} strokeDasharray="1.2 0.8" />
            <rect x={-b.width / 2} y={-b.length / 2} width={b.width} height={b.length} fill={colour(o.class)} fillOpacity={on ? 1 : 0.7} stroke={on ? 'var(--ink)' : 'none'} strokeWidth={0.4} />
            <path d={`M${-b.width / 2} ${-b.length / 2} h${b.width}`} stroke="var(--ink)" strokeWidth={0.3} />
          </g>
        )
      })}
      {RINGS.filter((d) => metre > 4 || d % 20 === 0).map((d) => (
        <text key={d} x={d * Math.sin(RAY) + 0.4} y={-d * Math.cos(RAY) - 0.4} fontSize={words} fill="var(--ink-2)" stroke="var(--sunken)" strokeWidth={words / 3} paintOrder="stroke" pointerEvents="none">{d} m</text>
      ))}
    </svg>
  )
}
