import type { Frame } from '../api'
import { colour, label } from '../format'

type Props = { frame: Frame; picture: string; labels: boolean; model: boolean; chosen: string | null; onChoose: (id: string | null) => void }

/** The camera picture with the labelled boxes (solid) and what the model finds (dashed). */
export function Camera({ frame, picture, labels, model, chosen, onChoose }: Props) {
  const size = frame.width / 90 // text size in pixels of the picture
  return (
    <div className="relative overflow-hidden rounded-xl border border-line bg-black" style={{ aspectRatio: `${frame.width} / ${frame.height}` }}>
      <img src={picture} alt={`Khung hình ${frame.frame} của chuỗi ${frame.sequence}`} className="absolute inset-0 h-full w-full" />
      <svg viewBox={`0 0 ${frame.width} ${frame.height}`} className="absolute inset-0 h-full w-full">
        {model && frame.detections?.map((d, i) => {
          const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = d.box
          return (
            <g key={i}>
              <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke="#000" strokeOpacity={0.5} strokeWidth={4} />
              <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke="#fff" strokeWidth={2} strokeDasharray="7 5" />
              <text className="max-sm:hidden" x={x1} y={Math.min(y1 + size, frame.height - 4)} textAnchor="end" fontSize={size} fill="#fff" stroke="#000" strokeWidth={3} paintOrder="stroke">
                {label(d.class)} {Math.round(d.confidence * 100)}%
              </text>
            </g>
          )
        })}
        {labels && frame.objects.map((o) => {
          const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = o.box
          const on = chosen === o.track_id
          return (
            <g key={o.track_id} onMouseEnter={() => onChoose(o.track_id)} onMouseLeave={() => onChoose(null)}>
              <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill={colour(o.class)} fillOpacity={on ? 0.35 : 0} stroke={colour(o.class)} strokeWidth={on ? 5 : 3} />
              <text className="max-sm:hidden" x={x0} y={Math.max(y0 - 4, size)} fontSize={size} fill="#fff" stroke="#000" strokeWidth={3} paintOrder="stroke">{label(o.class)} {o.track_id}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
