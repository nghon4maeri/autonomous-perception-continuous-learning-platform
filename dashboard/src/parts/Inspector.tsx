import type { ReactNode } from 'react'
import { XCircle } from 'lucide-react'
import type { Box3D, Frame, Track } from '../api'
import { colour, label, number } from '../format'
import { t } from '../i18n'
import { Mark } from './basics'
import { runs } from './Tracks'

const distance = (b: Box3D | null) => (b ? Math.hypot(b.x, b.y) : Infinity)
const Dot = ({ name }: { name: string }) => <span className="inline-block size-2 shrink-0 rounded-full" style={{ background: colour(name) }} />

/** Everything about one object, or the list of objects when none is chosen. */
export function Inspector({ frame, pinned, active, onHover, onPin }: { frame: Frame; pinned: Track | undefined; active: string | null; onHover: (id: string | null) => void; onPin: (id: string | null) => void }) {
  const say = t().frames
  if (pinned) return <One frame={frame} track={pinned} onBack={() => onPin(null)} />
  const near = [...frame.objects].sort((a, b) => distance(a.box3d) - distance(b.box3d))
  if (!near.length) return <p className="p-4 text-[13px]"><Mark kind="none">{say.none}</Mark></p>
  return (
    <>
      <h2 className="shrink-0 px-3 pt-2 pb-1 text-[13px] text-ink-2">{say.objects}</h2>
      {/* As many rows as there is room for; the rest goes on in a second column. */}
      <ul className="px-1.5 pb-1.5 text-[13px] lg:grid lg:min-h-0 lg:flex-1 lg:auto-cols-[minmax(0,1fr)] lg:grid-flow-col lg:grid-rows-[repeat(auto-fill,24px)]">
        {near.map((o) => (
          <li key={o.track_id}>
            <button title={`${label(o.class)} ${o.track_id}`} onClick={() => onPin(o.track_id)} onMouseEnter={() => onHover(o.track_id)} onMouseLeave={() => onHover(null)}
              className={`flex h-8 w-full items-center gap-1.5 rounded px-1.5 text-left lg:h-6 transition-colors hover:bg-sunken ${active === o.track_id ? 'bg-sunken' : ''}`}>
              <Dot name={o.class} /><span className="truncate">{label(o.class)}</span><span className="font-mono text-ink-2">{o.track_id}</span>
              {o.found === false && <span className="shrink-0 text-bad" title={say.missedTag}><XCircle size={14} strokeWidth={1.5} aria-hidden /><span className="sr-only">{say.missedTag}</span></span>}
              <span className="ml-auto whitespace-nowrap tabular-nums">{o.box3d ? `${number(distance(o.box3d), 1)} m` : <span className="text-ink-2">{say.noBox}</span>}</span>
            </button>
          </li>
        ))}
      </ul>
    </>
  )
}

function One({ frame, track, onBack }: { frame: Frame; track: Track; onBack: () => void }) {
  const say = t().frames
  const o = frame.objects.find((x) => x.track_id === track.track_id)
  const b = o?.box3d
  const facts: [string, ReactNode][] = [
    ...(b ? [
      [say.distance, `${number(distance(b), 1)} m`], [say.ahead, `${number(b.x, 1)} m`], [b.y >= 0 ? say.left : say.toRight, `${number(Math.abs(b.y), 1)} m`],
      [say.size, `${number(b.length, 1)} × ${number(b.width, 1)} × ${number(b.height, 1)} m`],
    ] as [string, ReactNode][] : []),
    ...(o && o.found !== undefined ? [[say.byModel, o.found === null ? <Mark kind="none">{say.notTrained}</Mark> : <Mark kind={o.found ? 'good' : 'bad'}>{o.found ? say.found : say.notFound}</Mark>] as [string, ReactNode]] : []),
    [say.seen, say.seenValue(track.frames[0]!, track.frames.at(-1)!)],
  ]
  return (
    <div className="p-3 text-[13px]">
      <div className="mb-2 flex items-center gap-2">
        <Dot name={track.class} /><h2 className="text-[15px] font-medium">{label(track.class)} <span className="font-mono font-normal text-ink-2">{track.track_id}</span></h2>
        <button onClick={onBack} className="ml-auto rounded px-1 text-link hover:underline">{say.back}</button>
      </div>
      {!o && <p className="mb-2"><Mark kind="none">{say.absent}</Mark></p>}
      {o && !b && <p className="mb-2"><Mark kind="none">{say.noBox}</Mark></p>}
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5">
        {facts.map(([name, value]) => <div key={name} className="contents"><dt className="text-ink-2">{name}</dt><dd className="text-right tabular-nums">{value}</dd></div>)}
      </dl>
      <Distance track={track} index={frame.index} />
    </div>
  )
}

const W = 320, H = 68, LEFT = 28, TOP = 8, BOTTOM = 18

function Distance({ track, index }: { track: Track; index: number }) {
  const values = track.distance.filter((d): d is number => d !== null)
  if (values.length < 2) return null
  const from = track.frames[0]!, to = track.frames.at(-1)!, top = Math.ceil(Math.max(...values) / 10) * 10
  const x = (f: number) => LEFT + ((f - from) / Math.max(to - from, 1)) * (W - LEFT - 4)
  const y = (d: number) => TOP + (1 - d / top) * (H - TOP - BOTTOM)
  const at = new Map(track.frames.map((f, i) => [f, track.distance[i] ?? null]))
  const lines = runs(track.frames.filter((f) => at.get(f) !== null)).map(([a, b]) => Array.from({ length: b - a + 1 }, (_, i) => `${x(a + i)},${y(at.get(a + i)!)}`).join(' '))
  const now = at.get(index)
  return (
    <figure className="mt-3">
      <figcaption className="mb-1 text-ink-2">{t().frames.overTime}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${t().frames.overTime}: ${number(Math.min(...values), 1)} – ${number(Math.max(...values), 1)}`}>
        {[0, top / 2, top].map((d) => (
          <g key={d}><line x1={LEFT} x2={W} y1={y(d)} y2={y(d)} stroke="var(--line)" /><text x={LEFT - 6} y={y(d) + 4} textAnchor="end" fontSize={11} fill="var(--ink-2)">{number(d)}</text></g>
        ))}
        {lines.map((l) => <polyline key={l} points={l} fill="none" stroke={colour(track.class)} strokeWidth={2} strokeLinejoin="round" />)}
        {now != null && <circle cx={x(index)} cy={y(now)} r={4} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2} />}
        <text x={LEFT} y={H - 3} fontSize={11} fill="var(--ink-2)">{from}</text><text x={W} y={H - 3} textAnchor="end" fontSize={11} fill="var(--ink-2)">{to}</text>
      </svg>
    </figure>
  )
}
