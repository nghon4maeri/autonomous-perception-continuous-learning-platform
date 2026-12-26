import { Pause, Play, SkipBack, SkipForward } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type CSSProperties } from 'react'
import { load, useApi, type Datasets, type Frame, type Sequence, type State } from '../api'
import { t } from '../i18n'
import { Bev } from '../parts/Bev'
import { Camera, type View } from '../parts/Camera'
import { Inspector } from '../parts/Inspector'
import { BUTTON, Choice, Loaded, Mark, Panel } from '../parts/basics'
import { Tracks } from '../parts/Tracks'
import { go, link } from '../route'

const STEP_MS = 100 // KITTI has 10 pictures a second
const SETTLE_MS = 40 // while someone drags the scrubber, the frames in between are not asked for

const picture = (f: { sequence: string; index: number }) => `/api/pictures/kitti_tracking/${f.sequence}/${f.index}`

async function decoded(src: string) {
  const image = new Image()
  image.src = src
  await image.decode?.().catch(() => undefined) // a missing picture still leaves the boxes to look at
}

/** The boxes and the picture of a frame, shown together: boxes that run ahead of the picture would look like errors. */
function useScene(ready: boolean, sequence: string, index: number, model: boolean, wait: number): State<Frame> {
  const [state, setState] = useState<{ data: Frame | null; error: string | null }>({ data: null, error: null })
  const [round, setRound] = useState(0)
  useEffect(() => {
    if (!ready) return
    const stop = new AbortController()
    const timer = setTimeout(() => {
      Promise.all([load<Frame>(`/api/frames/${encodeURIComponent(sequence)}/${index}${model ? '?model=true' : ''}`, stop.signal), decoded(picture({ sequence, index }))]).then(
        ([data]) => { if (!stop.signal.aborted) setState({ data, error: null }) },
        (e: Error) => { if (!stop.signal.aborted) setState({ data: null, error: e.message }) },
      )
    }, wait)
    return () => { clearTimeout(timer); stop.abort() }
  }, [ready, sequence, index, model, round]) // `wait` only matters at the moment of asking
  return { ...state, loading: state.data?.index !== index, retry: useCallback(() => setRound((r) => r + 1), []) }
}

const whole = (text: string | null) => (text && /^\d+$/.test(text) ? Number(text) : 0)

export function FramesScreen({ query }: { query: URLSearchParams }) {
  const asked = { sequence: query.get('sequence') ?? '0001', index: whole(query.get('frame')) }
  const [{ sequence, index }, setPlace] = useState(asked)
  const [playing, setPlaying] = useState(false)
  const [wanted, setView] = useState<View | null>(null)
  const [hovered, setHovered] = useState<string | null>(null)
  const [pinned, setPinned] = useState<string | null>(null)

  const lists = useApi<Datasets>('/api/datasets')
  const tracks = useApi<Sequence>(`/api/sequences/${encodeURIComponent(sequence)}`)
  const all = tracks.data?.sequence === sequence ? tracks.data : null
  const model = lists.data?.model ?? false
  const view = wanted ?? (model ? 'compare' : 'labels')
  const scene = useScene(!lists.loading, sequence, index, model && view !== 'labels', playing ? 0 : SETTLE_MS)
  const shown = scene.data?.sequence === sequence && scene.data.index === index
  const last = (all?.count ?? (scene.data?.sequence === sequence ? scene.data.count : index + 1)) - 1
  const active = hovered ?? pinned

  const seek = (to: number) => setPlace({ sequence, index: Math.min(Math.max(to, 0), last) })
  const move = (by: number) => { setPlaying(false); seek(index + by) }
  const toggle = () => { if (!playing && index >= last) seek(0); setPlaying(!playing) }
  const pin = (id: string | null, frame?: number) => { setPinned(id === pinned && frame === undefined ? null : id); if (frame !== undefined) { setPlaying(false); seek(frame) } }

  // A box that is gone never says that the pointer left it.
  useEffect(() => { setHovered((id) => (scene.data?.objects.some((o) => o.track_id === id) ? id : null)) }, [scene.data])

  // The address follows, but not ten times a second: browsers refuse that. It leads when a link or the back button changes it.
  const address = link('frames', { sequence, frame: index })
  useEffect(() => {
    if (playing) return
    const timer = setTimeout(() => { if (window.location.hash !== address) go(address, true) }, 250)
    return () => clearTimeout(timer)
  }, [address, playing])
  useEffect(() => { setPlace((p) => (p.sequence === asked.sequence && p.index === asked.index ? p : asked)) }, [asked.sequence, asked.index])

  const shownAt = useRef(0)
  useEffect(() => {
    if (!playing || !shown) return
    if (index >= last) { setPlaying(false); return }
    const timer = setTimeout(() => setPlace({ sequence, index: index + 1 }), Math.max(0, STEP_MS - (performance.now() - shownAt.current)))
    return () => { clearTimeout(timer); shownAt.current = performance.now() }
  }, [playing, shown, index, last, sequence])

  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined)
  keys.current = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || (e.target as Element).closest?.('input, select, button, a, [role=button], [role=radio]')) return
    const act = { ArrowLeft: () => move(-1), ArrowRight: () => move(1), ' ': toggle }[e.key]
    if (act) { e.preventDefault(); act() }
  }
  useEffect(() => {
    const listen = (e: KeyboardEvent) => keys.current(e)
    window.addEventListener('keydown', listen)
    return () => window.removeEventListener('keydown', listen)
  }, [])

  const say = t().frames
  const PlayIcon = playing ? Pause : Play
  return (
    <div className="flex flex-col gap-3 p-3 lg:h-dvh lg:min-h-[560px]">
      <h1 className="sr-only">{t().nav.frames}</h1>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <label className="inline-flex items-center gap-2 text-[13px]">
          {say.sequence}
          <select value={sequence} onChange={(e) => { setPlaying(false); setPinned(null); setPlace({ sequence: e.target.value, index: 0 }) }} className="h-8 rounded-lg border border-line bg-surface px-2 font-mono">
            {(lists.data?.sequences ?? [{ name: sequence }]).map((s) => <option key={s.name}>{s.name}</option>)}
          </select>
          {all && <span className="text-ink-2">{say.split(t().splits[all.split] ?? all.split)}</span>}
        </label>
        <div className="flex gap-1">
          <button className={BUTTON} aria-label={say.previous} aria-keyshortcuts="ArrowLeft" disabled={index <= 0} onClick={() => move(-1)}><SkipBack size={16} strokeWidth={1.5} aria-hidden /></button>
          <button className={BUTTON} aria-label={playing ? say.pause : say.play} aria-keyshortcuts="Space" onClick={toggle}><PlayIcon size={16} strokeWidth={1.5} aria-hidden /></button>
          <button className={BUTTON} aria-label={say.next} aria-keyshortcuts="ArrowRight" disabled={index >= last} onClick={() => move(1)}><SkipForward size={16} strokeWidth={1.5} aria-hidden /></button>
        </div>
        {model
          ? <Choice<View> label={say.view} value={view} onChange={setView} options={[['labels', say.views.labels], ['model', say.views.model], ['compare', say.views.compare]]} />
          : lists.data && <span className="text-[13px] text-ink-2">{say.noModel}</span>}
        {view === 'compare' && scene.data?.detections && <Agreement frame={scene.data} />}
      </div>
      <Loaded state={scene}>
        {(f) => (
          <div className="grid min-h-0 flex-1 gap-3 lg:grid-cols-[minmax(0,1fr)_340px]">
            <div className="flex min-h-0 min-w-0 flex-col gap-3">
              {/* In a wide and low window the picture gives way, so that the bars below keep their room. */}
              <div className="mx-auto w-full shrink-0 lg:max-w-[calc((100dvh-360px)*var(--ratio))]" style={{ '--ratio': f.width / f.height } as CSSProperties}>
                <Camera frame={f} picture={picture(f)} view={view} active={active} onHover={setHovered} onPin={pin} />
              </div>
              <Panel className="flex min-h-0 flex-1 flex-col overflow-hidden">
                <Loaded state={{ ...tracks, data: all }}>{(s) => <Tracks sequence={s} index={Math.min(index, last)} active={active} pinned={pinned} onHover={setHovered} onPin={pin} onSeek={(i) => { setPlaying(false); seek(i) }} />}</Loaded>
              </Panel>
            </div>
            <Panel className="flex min-h-0 flex-col overflow-hidden">
              <figure className="flex min-h-0 flex-col border-b border-line">
                <Bev frame={f} compare={view === 'compare'} active={active} onHover={setHovered} onPin={pin} />
                <figcaption className="shrink-0 px-3 py-1.5 text-xs text-ink-2">{say.aboveNote}</figcaption>
              </figure>
              <div className="min-h-0 lg:flex lg:flex-[1_0_304px] lg:flex-col lg:overflow-y-auto"><Inspector frame={f} pinned={all?.tracks.find((x) => x.track_id === pinned)} active={active} onHover={setHovered} onPin={pin} /></div>
            </Panel>
          </div>
        )}
      </Loaded>
    </div>
  )
}

function Agreement({ frame }: { frame: Frame }) {
  const say = t().frames
  const boxes = (v: boolean | null) => frame.detections!.filter((d) => d.right === v).length
  const count = (v: boolean) => frame.objects.filter((o) => o.found === v).length
  return (
    <span className="flex flex-1 flex-wrap items-center gap-x-4 gap-y-1 text-[13px]">
      <Mark kind="good">{say.right(count(true))}</Mark><Mark kind="bad">{say.missed(count(false))}</Mark>
      <Mark kind="wait">{say.extra(boxes(false))}</Mark>
      {boxes(null) > 0 && <Mark kind="none">{say.unsaid(boxes(null))}</Mark>}
      <span className="text-xs text-ink-2 xl:ml-auto">{say.onlyThis}</span>
    </span>
  )
}
