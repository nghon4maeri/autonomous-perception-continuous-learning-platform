import type { Frame } from '../api'
import { colour, label } from '../format'
import { t } from '../i18n'

export type View = 'labels' | 'model' | 'compare'
type Props = { frame: Frame; picture: string; view?: View; active?: string | null; onHover?: (id: string | null) => void; onPin?: (id: string) => void }
type Drawn = { key: string; id?: string; box: number[]; stroke: string; dash?: string; width: number; text: string; below?: boolean }

const UNSAID = '#9a9a9f' // grey: nobody can say whether the model is right here

/** What each view draws. `compare` shows where the labels and the model disagree; what both have stays quiet. */
function drawn(frame: Frame, wanted: View, active?: string | null): Drawn[] {
  const view = wanted === 'compare' && !frame.detections ? 'labels' : wanted // the answer of the model is still on its way
  const labels = frame.objects.map((o): Drawn => {
    const missed = view === 'compare' && o.found === false
    return {
      key: `label ${o.track_id}`, id: o.track_id, box: o.box, text: missed ? `${t().frames.missedTag}: ${label(o.class)}` : `${label(o.class)} ${o.track_id}`,
      stroke: view === 'labels' ? colour(o.class) : missed ? '#ff5d5e' : o.found ? '#fff' : UNSAID, width: active === o.track_id ? 5 : view === 'labels' || missed ? 3 : 1.5,
    }
  })
  const found = (frame.detections ?? []).map((d, i): Drawn => ({
    key: `model ${i}`, box: d.box, below: true, width: view === 'compare' && d.right === null ? 1.5 : 3, dash: view === 'compare' ? '9 6' : undefined,
    stroke: view === 'compare' ? (d.right === null ? UNSAID : '#fbb315') : colour(d.class), text: view === 'compare' ? `${t().frames.extraTag}: ${label(d.class)}` : `${label(d.class)} ${Math.round(d.confidence * 100)}%`,
  }))
  if (view === 'labels') return labels
  if (view === 'model') return found
  return [...labels, ...found.filter((_, i) => !frame.detections![i]!.right)]
}

export function Camera({ frame, picture, view = 'labels', active, onHover, onPin }: Props) {
  const boxes = drawn(frame, view, active)
  const x = (v: number) => `${(v / frame.width) * 100}%`, y = (v: number) => `${(v / frame.height) * 100}%`
  return (
    <div className="relative overflow-hidden rounded-xl bg-black" style={{ aspectRatio: `${frame.width} / ${frame.height}` }}>
      <img src={picture} alt={t().frames.picture(frame.sequence, frame.frame)} className="absolute inset-0 h-full w-full" />
      <svg viewBox={`0 0 ${frame.width} ${frame.height}`} className="absolute inset-0 h-full w-full">
        {boxes.map(({ key, id, box: [x0 = 0, y0 = 0, x1 = 0, y1 = 0], stroke, dash, width }) => {
          const on = id !== undefined && id === active
          return (
            <g key={key} onMouseEnter={() => id && onHover?.(id)} onMouseLeave={() => id && onHover?.(null)} onClick={() => id && onPin?.(id)} className={id && onPin ? 'cursor-pointer' : undefined}>
              <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke="#000" strokeOpacity={0.45} strokeWidth={width + 2} />
              <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill={stroke} fillOpacity={on ? 0.3 : 0} stroke={stroke} strokeWidth={width} strokeDasharray={dash} />
            </g>
          )
        })}
      </svg>
      {/* Not part of the drawing: the words keep their size when the picture gets small. */}
      {boxes.filter((b) => view !== 'compare' || b.width >= 3).map(({ key, box: [x0 = 0, y0 = 0, x1 = 0, y1 = 0], text, below }) => (
        <span key={key} className="pointer-events-none absolute rounded-xs bg-black/60 px-1 text-xs leading-4 whitespace-nowrap text-white max-sm:hidden"
          style={{ ...(x0 > frame.width * 0.85 ? { right: x(frame.width - x1) } : { left: x(x0) }), ...(below ? { top: `min(${y(y1)}, 100% - 16px)` } : { top: `max(${y(y0)} - 17px, 0px)` }) }}>{text}</span>
      ))}
    </div>
  )
}
