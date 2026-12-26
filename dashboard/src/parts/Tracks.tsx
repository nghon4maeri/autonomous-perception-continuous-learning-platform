import { useMemo, useRef, type ChangeEvent, type MouseEvent } from 'react'
import type { Sequence, Track } from '../api'
import { colour, label } from '../format'
import { t } from '../i18n'

type Props = { sequence: Sequence; index: number; active: string | null; pinned: string | null; onHover: (id: string | null) => void; onPin: (id: string, frame?: number) => void; onSeek: (index: number) => void }

/** Runs of frames without a hole: an object that is hidden for a while has more than one. */
export function runs(frames: number[]): [number, number][] {
  const out: [number, number][] = []
  for (const f of frames) {
    const last = out.at(-1)
    if (last && f === last[1] + 1) last[1] = f
    else out.push([f, f])
  }
  return out
}

/** Puts the objects into as few rows as possible: one row takes the next object once the one before is gone. With a row for
 *  each object a long sequence of KITTI has 134 rows, with shared rows at most 21, so all of it is in sight. */
export function lanes(tracks: Track[], count: number): Track[][] {
  const gap = Math.ceil(count / 150) // frames between two objects, so that their bars do not touch
  const out: Track[][] = []
  for (const track of [...tracks].sort((a, b) => a.frames[0]! - b.frames[0]!)) {
    const lane = out.find((l) => l.at(-1)!.frames.at(-1)! + gap < track.frames[0]!)
    if (lane) lane.push(track)
    else out.push([track])
  }
  return out
}

/** Every object of the sequence as a bar over the time it is there, like the clips of a video editor. The line is the present
 *  frame. `onPin` with a frame always pins and goes there. */
export function Tracks({ sequence, index, active, pinned, onHover, onPin, onSeek }: Props) {
  const say = t().frames
  const last = Math.max(sequence.count - 1, 1)
  const rows = useMemo(() => lanes(sequence.tracks, sequence.count), [sequence])
  const area = useRef<HTMLDivElement>(null)
  const at = (f: number) => `${(f / last) * 100}%`
  const name = (track: Track) => say.trackButton(`${label(track.class)} ${track.track_id}`, track.frames[0]!, track.frames.at(-1)!)
  const under = (e: MouseEvent) => {
    const { left, width } = area.current!.getBoundingClientRect()
    return e.detail && width ? Math.min(Math.max(Math.round(((e.clientX - left) / width) * last), 0), sequence.count - 1) : null // null: the keyboard
  }
  const open = (e: MouseEvent, track: Track) => {
    e.stopPropagation()
    const first = track.frames[0]!, to = under(e) ?? (track.frames.includes(index) ? index : first)
    onPin(track.track_id, Math.min(Math.max(to, first), track.frames.at(-1)!))
  }
  const shown = sequence.tracks.find((x) => x.track_id === active)
  const classes = [...new Set(sequence.tracks.map((x) => x.class))]
  return (
    <div className="flex min-h-0 flex-1 flex-col px-3 pt-2 pb-3 text-xs">
      {/* The name of an object takes the place of the title, which has a fixed width: if this line changed its height, the bars would jump away from the pointer. */}
      <div className="flex min-h-5 shrink-0 flex-wrap items-center gap-x-4 whitespace-nowrap">
        <h2 className="w-60 truncate text-[13px]">{shown ? name(shown) : say.tracks}</h2>
        <span className="min-w-20 font-mono text-ink-2">{index} / {sequence.count - 1}</span>
        <span className="ml-auto flex flex-wrap gap-x-3 text-ink-2">
          {classes.map((c) => (
            <span key={c} className="inline-flex items-center gap-1.5"><span className="size-2 rounded-full" style={{ background: colour(c) }} />{label(c)} {sequence.tracks.filter((x) => x.class === c).length}</span>
          ))}
        </span>
      </div>
      <input type="range" aria-label={say.frame} min={0} max={last} value={index} onChange={(e: ChangeEvent<HTMLInputElement>) => onSeek(Number(e.target.value))} className="scrubber h-7 w-full shrink-0" />
      <div ref={area} className="relative grid min-h-0 flex-1 cursor-pointer content-start" style={{ gridTemplateRows: `repeat(${rows.length}, minmax(0, 20px))` }} onClick={(e) => onSeek(under(e) ?? index)}>
        {rows.map((row, i) => (
          <div key={i} className="relative">
            {row.map((track) => {
              const on = active === track.track_id, first = track.frames[0]!, long = Math.max(track.frames.at(-1)! - first, 1)
              return (
                <button key={track.track_id} aria-current={pinned === track.track_id || undefined} aria-label={name(track)} onClick={(e) => open(e, track)}
                  onMouseEnter={() => onHover(track.track_id)} onMouseLeave={() => onHover(null)} onFocus={() => onHover(track.track_id)} onBlur={() => onHover(null)}
                  className={`absolute inset-y-px min-w-1 rounded-xs ${on ? 'z-1 outline-2 outline-ink' : ''}`} style={{ left: at(first), width: at(long) }}>
                  {runs(track.frames).map(([a, b]) => (
                    <span key={a} className="absolute inset-y-0 min-w-0.5 rounded-xs" style={{ left: `${((a - first) / long) * 100}%`, width: `${((b - a) / long) * 100}%`, background: colour(track.class), opacity: on ? 1 : track.frames.includes(index) ? 0.85 : 0.4 }} />
                  ))}
                </button>
              )
            })}
          </div>
        ))}
        <span className="pointer-events-none absolute inset-y-0 z-2 w-0.5 bg-ink" style={{ left: `calc(${at(index)} - ${(index / last) * 2}px)` }} aria-hidden />
      </div>
    </div>
  )
}
