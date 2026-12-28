import { Dialog } from '@animate-ui/react/primitives/radix-ui/dialog'
import { ChevronLeft, ChevronRight, X } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react'
import { useApi, type Item, type Queue, type QueuePage } from '../api'
import { colour, day, label, mainReason, number, percent, strategy } from '../format'
import { t } from '../i18n'
import { BUTTON, Choice, Loaded, Mark, Panel, RunId } from '../parts/basics'
import { go, link } from '../route'

const FACETS = ['timeofday', 'weather', 'has'] as const
/** The score that decided which pictures are in a set. Random sets have none. */
const PICKED_BY: Record<string, Score> = { instability: 'instability', novelty_diversity: 'novelty', log: 'score' }
type Score = 'instability' | 'novelty' | 'score'
type Facet = (typeof FACETS)[number]
type Filter = Partial<Record<Facet, string>>

const value = (facet: Facet, v: string) => (facet === 'has' ? label(v) : (facet === 'timeofday' ? t().pictures.times[v] : t().pictures.weathers[v]) ?? v)

/** Addresses count pictures from 1. */
const place = (text: string | null) => (text && /^[1-9]\d*$/.test(text) ? Number(text) - 1 : null)

export function PicturesScreen({ query }: { query: URLSearchParams }) {
  const state = useApi<Queue[]>('/api/queues')
  return (
    <div className="p-4 lg:p-0">
      <h1 className="sr-only">{t().nav.pictures}</h1>
      <Loaded state={state}>
        {(queues) => {
          const chosen = queues.find((q) => q.id === query.get('set')) ?? queues.find((q) => q.strategy === 'instability') ?? queues[0]
          if (!chosen) return <Panel className="p-4 lg:m-6"><Mark kind="none">{t().pictures.none}</Mark></Panel>
          const filter = Object.fromEntries(FACETS.flatMap((f) => (query.get(f) ? [[f, query.get(f)!]] : []))) as Filter
          return <PictureSet key={chosen.id} queues={queues} queue={chosen} filter={filter} from={place(query.get('from')) ?? 0} picture={place(query.get('picture'))} />
        }}
      </Loaded>
    </div>
  )
}

const GAP = 6, MOST = 60 // MOST: what the server gives in one answer
type Grid = { columns: number; limit: number; width: number }
const FLOWING: Grid = { columns: 0, limit: 24, width: 0 }

/** How many pictures of `least` to twice `least` px fill `width` x `height` without scrolling: as many as possible among the grids that leave almost no space empty. */
export function fit(width: number, height: number, ratio: number, least: number): Grid {
  const grids: (Grid & { covered: number })[] = []
  for (let columns = 1; columns <= MOST; columns++)
    for (let rows = 1; rows * columns <= MOST; rows++) {
      const w = Math.floor(Math.min((width - (columns - 1) * GAP) / columns, ((height - (rows - 1) * GAP) / rows) * ratio))
      if (w >= least && w <= 2 * least) grids.push({ columns, limit: rows * columns, width: w, covered: (rows * columns * w * w) / ratio })
    }
  const best = Math.max(...grids.map((g) => g.covered))
  const { columns, limit, width: w } = grids.filter((g) => g.covered >= 0.95 * best).sort((a, b) => b.limit - a.limit)[0] ?? { columns: 1, limit: 1, width: Math.floor(Math.min(width, height * ratio)) }
  return { columns, limit, width: w }
}

/** Measures the free space for the pictures, also when the window changes. On a small window the pictures flow and the page scrolls. */
function useFit(box: RefObject<HTMLDivElement | null>, ratio: number, least: number) {
  const [grid, setGrid] = useState<Grid | null>(null)
  useLayoutEffect(() => {
    const measure = () => {
      const { clientWidth: w = 0, clientHeight: h = 0 } = box.current ?? {}
      const next = w && h && window.matchMedia('(min-width: 1024px)').matches ? fit(w, h, ratio, least) : FLOWING
      setGrid((g) => (g?.columns === next.columns && g.limit === next.limit && g.width === next.width ? g : next))
    }
    measure()
    const watch = new ResizeObserver(measure)
    if (box.current) watch.observe(box.current)
    return () => watch.disconnect()
  }, [box, ratio, least])
  return grid
}

/** The arrow keys, on the whole window: a button that gets disabled at the end of the set takes the focus with it. */
function useArrows(act: (by: -1 | 1) => void) {
  const latest = useRef(act)
  latest.current = act
  useEffect(() => {
    const listen = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || (e.target as Element).closest?.('input, select, [role=radio]')) return
      if (e.key === 'ArrowLeft') latest.current(-1)
      if (e.key === 'ArrowRight') latest.current(1)
    }
    window.addEventListener('keydown', listen)
    return () => window.removeEventListener('keydown', listen)
  }, [])
}

/** `picture` is the one that is open large, by its number in the set: that number stays true when the window and so the page gets another size. */
function PictureSet({ queues, queue, filter, from, picture }: { queues: Queue[]; queue: Queue; filter: Filter; from: number; picture: number | null }) {
  const say = t().pictures
  const wide = queue.strategy === 'log' // KITTI pictures are three times as wide as high
  const [boxes, setBoxes] = useState(true)
  const [size, setSize] = useState<'small' | 'large'>('small')
  const room = useRef<HTMLDivElement>(null)
  const grid = useFit(room, wide ? 1242 / 375 : 16 / 9, size === 'small' ? 180 : 340)
  const limit = grid?.limit ?? 1, start = Math.floor((picture ?? from) / limit) * limit
  const state = useApi<QueuePage>(grid && `/api/queues/${queue.id}?${new URLSearchParams({ start: String(start), limit: String(limit), ...filter })}`)
  const matching = state.data?.matching ?? 0
  const to = (next: { from?: number; picture?: number; filter?: Filter }, replace = false) =>
    go(link('pictures', { set: queue.id, ...(next.filter ?? filter), from: next.from ? next.from + 1 : undefined, picture: next.picture === undefined ? undefined : next.picture + 1 }), replace)
  const more = { [-1]: start > 0, 1: start + limit < matching }
  const turn = (by: -1 | 1) => { if (more[by]) to({ from: start + by * limit }) }

  useArrows((by) => { if (picture === null) turn(by) })
  const beyond = state.data?.start === start && start > 0 && start >= matching // an old address, or a filter that leaves fewer pictures
  useEffect(() => { if (beyond) to({ from: Math.max(matching - 1, 0) }, true) }, [beyond])

  return (
    <div className="flex flex-col gap-6 lg:grid lg:h-dvh lg:min-h-[560px] lg:grid-cols-[248px_minmax(0,1fr)] lg:gap-0">
      <aside className="text-[13px] max-lg:contents lg:flex lg:flex-col lg:overflow-y-auto lg:border-r lg:border-line lg:p-4">
        <div className="mb-5 max-lg:mb-0">
          <h2 className="px-2 pb-1 text-ink-2">{say.sets}</h2>
          <ul>
            {queues.map((q) => (
              <li key={q.id}>
                <a href={link('pictures', { set: q.id })} aria-current={q === queue ? 'true' : undefined}
                  className="flex min-h-8 items-center justify-between gap-2 rounded-lg px-2 transition-colors hover:bg-sunken aria-[current=true]:bg-sunken">
                  {strategy(q.strategy)}<span className="text-ink-2 tabular-nums">{number(q.count)}</span>
                </a>
              </li>
            ))}
          </ul>
        </div>
        <Against queue={queue} queues={queues} />
        <p className="mt-auto flex flex-wrap items-center gap-x-3 px-2 text-ink-2 max-lg:order-last"><time>{day(queue.time)}</time><RunId id={queue.run} /></p>
      </aside>
      <section aria-label={strategy(queue.strategy)} className="flex min-h-0 min-w-0 flex-col lg:p-4">
        <header className="mb-3 grid shrink-0 gap-3">
          <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
            <div className="min-w-0 flex-1 basis-72">
              <h2 className="text-lg leading-tight font-medium">{strategy(queue.strategy)}</h2>
              <p className="mt-0.5 text-[13px] text-ink-2">{say.about[queue.strategy.startsWith('random') ? 'random' : queue.strategy]}</p>
            </div>
            <nav aria-label={say.pages} className="flex items-center gap-2 text-[13px]">
              <button className={BUTTON} aria-label={say.before} aria-keyshortcuts="ArrowLeft" disabled={!more[-1]} onClick={() => turn(-1)}><ChevronLeft size={16} strokeWidth={1.5} aria-hidden /></button>
              <span className="text-ink-2 tabular-nums">{say.page(number(start / limit + 1), number(Math.max(Math.ceil(matching / limit), 1)))}</span>
              <button className={BUTTON} aria-label={say.after} aria-keyshortcuts="ArrowRight" disabled={!more[1]} onClick={() => turn(1)}><ChevronRight size={16} strokeWidth={1.5} aria-hidden /></button>
            </nav>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[13px]">
            {FACETS.map((facet) => {
              const counts = Object.entries(state.data?.facets[facet] ?? {})
              const name = { timeofday: say.time, weather: say.weather, has: say.has }[facet]
              return counts.length > 0 && (
                <select key={facet} aria-label={name} value={filter[facet] ?? ''} onChange={(e) => to({ filter: { ...filter, [facet]: e.target.value || undefined } })}
                  className={`h-8 rounded-lg border bg-surface px-2 ${filter[facet] ? 'border-ink' : 'border-line text-ink-2'}`}>
                  <option value="">{say.any(name)}</option>
                  {counts.map(([v, n]) => <option key={v} value={v}>{value(facet, v)} ({number(n)})</option>)}
                </select>
              )
            })}
            {Object.keys(filter).length > 0 && <button className={BUTTON} aria-label={say.clear} title={say.clear} onClick={() => to({ filter: {} })}><X size={16} strokeWidth={1.5} aria-hidden /></button>}
            <span className="text-ink-2">{state.data && say.count(number(matching), number(queue.count))}</span>
            <span className="ml-auto flex flex-wrap items-center gap-x-4 gap-y-2">
              {!wide && <label className="inline-flex min-h-8 cursor-pointer items-center gap-2"><input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} className="size-4 accent-(--ink)" />{say.boxes}</label>}
              <Choice label={say.pageSize} value={size} onChange={setSize} options={[['small', say.small], ['large', say.large]]} />
            </span>
          </div>
        </header>
        <div ref={room} className="lg:min-h-0 lg:flex-1 lg:overflow-hidden">
          <Loaded state={state}>
            {(data) => (
              <>
                {!data.items.length && <p className="text-sm"><Mark kind="none">{say.noMatch}</Mark></p>}
                <ul className={`grid gap-1.5 ${grid?.columns ? '' : size === 'small' ? 'grid-cols-[repeat(auto-fill,minmax(150px,1fr))]' : 'grid-cols-1'}`} style={grid?.columns ? { gridTemplateColumns: `repeat(${grid.columns}, ${grid.width}px)` } : undefined}>
                  {data.items.slice(0, limit).map((item, i) => <li key={item.name}><Tile item={item} number={data.start + i} by={PICKED_BY[queue.strategy]} boxes={boxes} onOpen={() => to({ picture: data.start + i })} /></li>)}
                </ul>
                <Viewer number={picture} count={matching} item={picture === null ? undefined : data.items[picture - data.start]} boxes={boxes} onClose={() => to({ from: picture ?? from }, true)} onMove={(n) => to({ picture: n }, true)} />
              </>
            )}
          </Loaded>
        </div>
      </section>
    </div>
  )
}

/** What this set has more or less of than the sets that were picked at random from the same data. */
function Against({ queue, queues }: { queue: Queue; queues: Queue[] }) {
  const say = t().pictures
  const random = queues.filter((q) => q.dataset === queue.dataset && q.strategy.startsWith('random'))
  if (!random.length || random.includes(queue)) return null
  const share = (q: Queue, key: string) => (q.content[key] === undefined ? null : q.content[key] / q.count)
  const rows = ([[say.night, 'night', percent], [say.wet, 'rain_or_snow', percent], [say.people, 'boxes_Pedestrian', (v: number) => number(v, 1)], [say.empty, 'without_objects', percent]] as const).flatMap(([name, key, show]) => {
    const mine = share(queue, key), others = random.map((q) => share(q, key))
    if (mine === null || others.some((v) => v === null)) return []
    const usual = (others as number[]).reduce((a, b) => a + b, 0) / others.length
    return [{ name, mine: show(mine), usual: show(usual), at: mine / (Math.max(mine, usual) || 1), tick: usual / (Math.max(mine, usual) || 1) }]
  })
  return (
    <div className="mb-5 px-2 max-lg:order-1">
      <h2 className="pb-2 text-ink-2">{say.against}</h2>
      <dl className="grid gap-2.5">
        {rows.map((r) => (
          <div key={r.name}>
            <div className="flex justify-between gap-2"><dt>{r.name}</dt><dd className="font-medium tabular-nums">{r.mine}</dd></div>
            <div aria-hidden className="relative my-0.5 h-1.5 rounded-xs bg-sunken">
              <span className="absolute inset-y-0 left-0 rounded-xs bg-(--bar)" style={{ width: `${r.at * 100}%` }} />
              <span className="absolute -inset-y-0.5 w-0.5 bg-ink" style={{ left: `calc(${r.tick * 100}% - 2px)` }} />
            </div>
            <dd className="text-xs text-ink-2 tabular-nums">{say.randomIs(r.usual)}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

const objects = (item: Item) => {
  const count: Record<string, number> = {}
  item.boxes?.forEach((b) => { count[b.class] = (count[b.class] ?? 0) + 1 })
  return Object.entries(count).map(([c, n]) => `${n} ${label(c).toLowerCase()}`).join(', ')
}

const score = (item: Item, k: Score) => (typeof item[k] === 'number' ? `${t().pictures.scores[k]} ${number(item[k], 2)}` : '')
const scores = (item: Item) => (['instability', 'novelty', 'score'] as const).map((k) => score(item, k))

/** The picture with its labelled boxes. */
function Shot({ item, boxes, stroke, lazy }: { item: Item; boxes: boolean; stroke: number; lazy?: boolean }) {
  const [missing, setMissing] = useState(false)
  const [w, h] = item.size ?? [1242, 375]
  return (
    <span className="relative block overflow-hidden bg-sunken" style={{ aspectRatio: `${w} / ${h}` }}>
      {missing
        ? <span className="flex h-full items-center justify-center p-2 text-center text-xs text-ink-2">{t().pictures.missing}</span>
        : <img src={item.picture} alt={t().pictures.alt(item.name, objects(item))} loading={lazy ? 'lazy' : undefined} decoding="async" onError={() => setMissing(true)} className="absolute inset-0 h-full w-full object-cover" />}
      {boxes && !missing && item.boxes && (
        <svg viewBox={`0 0 ${w} ${h}`} className="absolute inset-0 h-full w-full" aria-hidden>
          {item.boxes.map((b, i) => {
            const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = b.box
            return <rect key={i} x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke={colour(b.class)} strokeWidth={stroke} vectorEffect="non-scaling-stroke" />
          })}
        </svg>
      )}
    </span>
  )
}

function Tile({ item, number: n, by, boxes, onOpen }: { item: Item; number: number; by: Score | undefined; boxes: boolean; onOpen: () => void }) {
  const why = by ? [score(item, by), mainReason(item.signals)].filter(Boolean).join(', ') : ''
  const named = (name: string) => (why ? `${name}, ${why}` : name)
  const inside = (
    <>
      <Shot item={item} boxes={boxes} stroke={1.5} lazy />
      {why && <span className="absolute bottom-1 left-1 max-w-[calc(100%-8px)] truncate rounded bg-black/70 px-1.5 text-xs text-white tabular-nums">{why}</span>}
    </>
  )
  const look = 'relative block w-full overflow-hidden rounded-md outline-offset-2 hover:outline-2 hover:outline-ink'
  return item.sequence
    ? <a className={look} href={link('frames', { sequence: item.sequence, frame: item.index ?? 0 })} aria-label={named(t().pictures.openFrame(item.name))}>{inside}</a>
    : <button className={look} data-picture={n} onClick={onOpen} aria-label={named(t().pictures.open(item.name))}>{inside}</button>
}

/** Picture `number` of `count` as large as the window allows. Its neighbours can be on another page. */
function Viewer({ number: n, count, item, onMove, onClose, boxes }: { number: number | null; count: number; item: Item | undefined; onMove: (n: number) => void; onClose: () => void; boxes: boolean }) {
  const say = t().pictures
  const held = useRef({ item, n }) // the picture before stays until the next page is there
  if (item) held.current = { item, n }
  const shown = n === null ? undefined : item ?? held.current.item
  const [w, h] = shown?.size ?? [1242, 375]
  const can = (by: -1 | 1) => n !== null && n + by >= 0 && n + by < count
  const move = (by: -1 | 1) => { if (n !== null && can(by)) onMove(n + by) }
  useArrows(move)
  return (
    <Dialog.Root open={!!shown} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-20 bg-black/70" />
        {shown && (
          <Dialog.Content aria-describedby={undefined} onCloseAutoFocus={(e) => { // to the picture that was open last, not to the first one
            const tile = document.querySelector<HTMLElement>(`[data-picture="${held.current.n}"]`)
            if (tile) { e.preventDefault(); tile.focus() }
          }}
            className="fixed inset-0 z-20 m-auto h-fit max-h-dvh overflow-y-auto rounded-xl border border-line bg-surface outline-none" style={{ width: `min(1600px, 100vw - 32px, (100dvh - 128px) * ${w / h})` }}>
            <Shot key={shown.name} item={shown} boxes={boxes} stroke={2} />
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3">
              <div className="min-w-0 flex-1 text-[13px]">
                <Dialog.Title className="text-[15px] font-medium">{objects(shown) || say.noObjects}</Dialog.Title>
                <p className="text-ink-2">
                  {[shown.timeofday && (say.times[shown.timeofday] ?? shown.timeofday), shown.weather && (say.weathers[shown.weather] ?? shown.weather), ...scores(shown)].filter(Boolean).join(', ')}
                  <span className="ml-3 font-mono">{shown.name}</span>
                </p>
              </div>
              <div className="flex gap-1">
                <button className={BUTTON} aria-label={say.previous} disabled={!can(-1)} onClick={() => move(-1)}><ChevronLeft size={16} strokeWidth={1.5} aria-hidden /></button>
                <button className={BUTTON} aria-label={say.next} disabled={!can(1)} onClick={() => move(1)}><ChevronRight size={16} strokeWidth={1.5} aria-hidden /></button>
                <Dialog.Close className={BUTTON}>{t().close}</Dialog.Close>
              </div>
            </div>
          </Dialog.Content>
        )}
      </Dialog.Portal>
    </Dialog.Root>
  )
}
