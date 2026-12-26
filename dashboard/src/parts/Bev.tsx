import type { Frame } from '../api'
import { colour, label, number } from '../format'

const FRONT = 70, BACK = 6, SIDE = 32
const RAY = (24 * Math.PI) / 180 // the distances stand on this ray, beside the lanes

/** The labelled objects from above. Ego frame: X forward is up, Y left is left. A wrong frame shows at once: cars beside the road. */
export function Bev({ frame, chosen, onChoose }: { frame: Frame; chosen: string | null; onChoose: (id: string | null) => void }) {
  const objects = frame.objects.filter((o) => o.box3d && o.box3d.x < FRONT + 3 && Math.abs(o.box3d.y) < SIDE + 3)
  const half = frame.focal ? Math.atan(frame.width / 2 / frame.focal) : null
  const far = FRONT + BACK
  return (
    <svg viewBox={`${-SIDE} ${-FRONT} ${2 * SIDE} ${FRONT + BACK}`} className="w-full rounded-xl border border-line bg-surface" role="group"
      aria-label={`Nhìn từ trên xuống: ${objects.length} vật quanh xe`}>
      {half && <path d={`M0 0 L${-Math.tan(half) * far} ${-far} L${Math.tan(half) * far} ${-far} Z`} fill="var(--sunken)" />}
      {[10, 20, 30, 40, 50, 60].map((d) => (
        <g key={d}>
          <circle r={d} fill="none" stroke="var(--line)" strokeWidth={0.15} />
          <text x={d * Math.sin(RAY) + 0.4} y={-d * Math.cos(RAY) - 0.4} fontSize={1.7} fill="var(--ink-2)">{d} m</text>
        </g>
      ))}
      <rect x={-0.9} y={-2.4} width={1.8} height={4.8} rx={0.5} fill="var(--ink)" />
      {objects.map((o) => {
        const b = o.box3d!
        const on = chosen === o.track_id
        return (
          <g key={o.track_id} transform={`translate(${-b.y} ${-b.x}) rotate(${(-b.yaw * 180) / Math.PI})`} tabIndex={0} role="img"
            aria-label={`${label(o.class)} ${o.track_id}, cách ${number(Math.hypot(b.x, b.y), 1)} m`}
            onMouseEnter={() => onChoose(o.track_id)} onMouseLeave={() => onChoose(null)} onFocus={() => onChoose(o.track_id)} onBlur={() => onChoose(null)}>
            <rect x={-b.width / 2 - 1} y={-b.length / 2 - 1} width={b.width + 2} height={b.length + 2} fill="transparent" />
            <rect x={-b.width / 2} y={-b.length / 2} width={b.width} height={b.length} fill={colour(o.class)} fillOpacity={on ? 1 : 0.65} stroke={on ? 'var(--ink)' : 'none'} strokeWidth={0.4} />
            <path d={`M${-b.width / 2} ${-b.length / 2} h${b.width}`} stroke="var(--ink)" strokeWidth={0.3} />
          </g>
        )
      })}
    </svg>
  )
}
