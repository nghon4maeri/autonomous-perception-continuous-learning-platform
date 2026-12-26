import { useEffect, useRef, type ChangeEvent, type MouseEvent } from 'react'
import type { Sequence, Track } from '../api'
import { colour, label } from '../format'
import { t } from '../i18n'

const ROW = 24 // px, the height of h-6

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

/** `onPin` with a frame always pins and goes there; without one it pins or unpins.
 *  One row for each object of the sequence, like the tracks of a video editor. The line shows the present frame. */
export function Tracks({ sequence, index, active, pinned, onHover, onPin, onSeek }: Props) {
  const last = Math.max(sequence.count - 1, 1)
  const at = (f: number) => `${(f / last) * 100}%`
  const here = (track: Track) => track.frames.includes(index)
  // Keeps the objects of the present frame in sight, and leaves the list alone as long as one of them is.
  const list = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const box = list.current, rows = sequence.tracks.flatMap((track, i) => (track.frames.includes(index) ? [i * ROW] : []))
    if (box && rows.length && !rows.some((y) => y >= box.scrollTop && y + ROW <= box.scrollTop + box.clientHeight)) box.scrollTop = rows[0]! - 2 * ROW
  }, [sequence, index])
  const seek = (e: MouseEvent<HTMLDivElement>) => {
    const { left, width } = e.currentTarget.getBoundingClientRect()
    return Math.min(Math.max(Math.round(((e.clientX - left) / width) * last), 0), sequence.count - 1)
  }
  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] text-xs">
      <div className="grid grid-cols-[104px_minmax(0,1fr)] items-center pr-3 pl-1 sm:grid-cols-[152px_minmax(0,1fr)]">
        <span className="px-2 font-mono text-ink-2">{index} / {sequence.count - 1}</span>
        <input type="range" aria-label={t().frames.frame} min={0} max={last} value={index} onChange={(e: ChangeEvent<HTMLInputElement>) => onSeek(Number(e.target.value))} className="scrubber h-8 w-full" />
      </div>
      <div ref={list} className="min-h-0 overflow-y-auto max-lg:max-h-72">
        <div className="relative grid grid-cols-[104px_minmax(0,1fr)] pr-3 pl-1 sm:grid-cols-[152px_minmax(0,1fr)]">
          {sequence.tracks.map((track) => {
            const on = active === track.track_id, now = here(track)
            const spans = runs(track.frames)
            return (
              <div key={track.track_id} className="contents" onMouseEnter={() => onHover(track.track_id)} onMouseLeave={() => onHover(null)}>
                <button onClick={() => onPin(track.track_id, now ? undefined : track.frames[0])} aria-pressed={pinned === track.track_id}
                  aria-label={t().frames.trackButton(`${label(track.class)} ${track.track_id}`, track.frames[0]!, track.frames.at(-1)!)}
                  className={`flex h-6 items-center gap-2 rounded-l px-2 text-left ${on ? 'bg-sunken' : ''} ${now ? 'text-ink' : 'text-ink-2'}`}>
                  <span className="size-2 shrink-0 rounded-full" style={{ background: colour(track.class), opacity: now ? 1 : 0.45 }} />
                  <span className="truncate">{label(track.class)}</span><span className="ml-auto font-mono">{track.track_id}</span>
                </button>
                <div className={`relative h-6 cursor-pointer ${on ? 'bg-sunken' : ''}`} onClick={(e) => onPin(track.track_id, seek(e))}>
                  {spans.map(([a, b]) => (
                    <span key={a} className="absolute top-2 h-2 min-w-0.5 rounded-xs" style={{ left: at(a), width: `${((b - a) / last) * 100}%`, background: colour(track.class), opacity: on ? 1 : now ? 0.85 : 0.4 }} />
                  ))}
                </div>
              </div>
            )
          })}
          <div className="pointer-events-none absolute inset-y-0 right-3 left-[108px] sm:left-[156px]" aria-hidden>
            <span className="absolute inset-y-0 w-0.5 bg-ink" style={{ left: `calc(${at(index)} - ${(index / last) * 2}px)` }} />
          </div>
        </div>
      </div>
    </div>
  )
}
