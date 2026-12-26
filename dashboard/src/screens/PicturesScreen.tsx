import { Dialog } from '@animate-ui/react/primitives/radix-ui/dialog'
import { ChevronLeft, ChevronRight, X } from 'lucide-react'
import { useState } from 'react'
import { useApi, type Item, type Queue, type QueuePage } from '../api'
import { colour, day, label, number, percent, strategy } from '../format'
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
          return <PictureSet key={chosen.id} queues={queues} queue={chosen} filter={filter} page={Math.max(Number(query.get('page') ?? 1) || 1, 1)} />
        }}
      </Loaded>
    </div>
  )
}

function PictureSet({ queues, queue, filter, page }: { queues: Queue[]; queue: Queue; filter: Filter; page: number }) {
  const say = t().pictures
  const state = useApi<QueuePage>(`/api/queues/${queue.id}?${new URLSearchParams({ page: String(page - 1), ...filter })}`)
  const [boxes, setBoxes] = useState(true)
  const [size, setSize] = useState<'small' | 'large'>('small')
  const [details, setDetails] = useState(false) // only on a narrow window, where the filters would push the pictures away
  const [open, setOpen] = useState<number | null>(null)
  const to = (next: { set?: string; page?: number; filter?: Filter }) => go(link('pictures', { set: next.set ?? queue.id, ...(next.filter ?? filter), ...(next.page && next.page > 1 ? { page: next.page } : {}) }))
  const wide = queue.strategy === 'log' // KITTI pictures are three times as wide as high
  return (
    <div className="grid gap-6 lg:min-h-dvh lg:grid-cols-[272px_minmax(0,1fr)] lg:gap-0">
      <aside className="text-[13px] lg:sticky lg:top-0 lg:h-dvh lg:overflow-y-auto lg:border-r lg:border-line lg:p-4">
        <h2 className="px-2 pb-1 text-ink-2">{say.sets}</h2>
        <ul className="mb-6">
          {queues.map((q) => (
            <li key={q.id}>
              <a href={link('pictures', { set: q.id })} aria-current={q === queue ? 'true' : undefined}
                className="flex min-h-8 items-center justify-between gap-2 rounded-lg px-2 transition-colors hover:bg-sunken aria-[current=true]:bg-sunken">
                {strategy(q.strategy)}<span className="text-ink-2 tabular-nums">{number(q.count)}</span>
              </a>
            </li>
          ))}
        </ul>
        <button className={`${BUTTON} mb-4 w-full lg:hidden`} aria-expanded={details} onClick={() => setDetails(!details)}>{say.filters}</button>
        <div className={details ? '' : 'max-lg:hidden'}>
        <Against queue={queue} queues={queues} />
        {FACETS.map((facet) => {
          const counts = Object.entries(state.data?.facets[facet] ?? {})
          if (!counts.length) return null
          const most = Math.max(...counts.map(([, n]) => n))
          return (
            <fieldset key={facet} className="mb-6">
              <legend className="px-2 pb-1 text-ink-2">{{ timeofday: say.time, weather: say.weather, has: say.has }[facet]}</legend>
              {counts.map(([v, n]) => {
                const on = filter[facet] === v
                return (
                  <button key={v} aria-pressed={on} onClick={() => to({ filter: { ...filter, [facet]: on ? undefined : v } })}
                    className={`relative grid h-8 w-full grid-cols-[1fr_auto] items-center rounded-lg px-2 text-left transition-colors hover:bg-sunken ${on ? 'bg-sunken font-medium' : ''}`}>
                    <span className="inline-flex items-center gap-2">{facet === 'has' && <span className="size-2 rounded-full" style={{ background: colour(v) }} />}{value(facet, v)}</span>
                    <span className="font-normal text-ink-2 tabular-nums">{number(n)}</span>
                    <span aria-hidden className={`absolute bottom-0.5 left-2 h-0.5 ${on ? 'bg-ink' : 'bg-grid'}`} style={{ width: `calc((100% - 16px) * ${n / most})` }} />
                  </button>
                )
              })}
            </fieldset>
          )
        })}
        </div>
      </aside>
      <section aria-label={strategy(queue.strategy)} className="min-w-0 lg:p-6">
        <header className="mb-4 flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
          <div>
            <h2 className="text-xl font-medium">{strategy(queue.strategy)}</h2>
            <p className="text-sm text-ink-2">{say.about[queue.strategy.startsWith('random') ? 'random' : queue.strategy]}</p>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[13px]">
            <span className="text-ink-2">{state.data && say.count(number(state.data.matching), number(queue.count))}</span>
            {Object.keys(filter).length > 0 && <button className={BUTTON} onClick={() => to({ filter: {} })}><X size={14} strokeWidth={1.5} aria-hidden />{say.clear}</button>}
            {!wide && <label className="inline-flex min-h-8 cursor-pointer items-center gap-2"><input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} className="size-4 accent-(--ink)" />{say.boxes}</label>}
            <Choice label={say.pageSize} value={size} onChange={setSize} options={[['small', say.small], ['large', say.large]]} />
          </div>
        </header>
        <Loaded state={state}>
          {(data) => (
            <>
              {!data.items.length && <p className="text-sm"><Mark kind="none">{say.noMatch}</Mark></p>}
              <ul className={`grid gap-1.5 ${size === 'small' ? 'grid-cols-[repeat(auto-fill,minmax(180px,1fr))]' : 'grid-cols-[repeat(auto-fill,minmax(min(100%,340px),1fr))]'}`}>
                {data.items.map((item, i) => <li key={item.name}><Tile item={item} by={PICKED_BY[queue.strategy]} boxes={boxes} onOpen={() => setOpen(i)} /></li>)}
              </ul>
              <nav aria-label={say.pages} className="mt-6 flex flex-wrap items-center gap-3 text-[13px]">
                <button className={BUTTON} disabled={page <= 1} onClick={() => to({ page: page - 1 })}>{say.before}</button>
                <span className="text-ink-2">{say.page(page, data.pages)}</span>
                <button className={BUTTON} disabled={page >= data.pages} onClick={() => to({ page: page + 1 })}>{say.after}</button>
                <span className="ml-auto flex items-center gap-3 text-ink-2"><time>{day(queue.time)}</time><RunId id={queue.run} /></span>
              </nav>
              <Viewer items={data.items} index={open} onIndex={setOpen} boxes={boxes} />
            </>
          )}
        </Loaded>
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
    <div className="mb-6 px-2">
      <h2 className="pb-2 text-ink-2">{say.against}</h2>
      <dl className="grid gap-3">
        {rows.map((r) => (
          <div key={r.name}>
            <div className="flex justify-between gap-2"><dt>{r.name}</dt><dd className="font-medium tabular-nums">{r.mine}</dd></div>
            <div aria-hidden className="relative my-1 h-1.5 rounded-xs bg-sunken">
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

function Tile({ item, by, boxes, onOpen }: { item: Item; by: Score | undefined; boxes: boolean; onOpen: () => void }) {
  const why = by ? score(item, by) : ''
  const named = (name: string) => (why ? `${name}, ${why}` : name)
  const inside = (
    <>
      <Shot item={item} boxes={boxes} stroke={1.5} lazy />
      {why && <span className="absolute bottom-1 left-1 rounded bg-black/70 px-1.5 text-xs text-white tabular-nums">{why}</span>}
    </>
  )
  const look = 'relative block w-full overflow-hidden rounded-md outline-offset-2 hover:outline-2 hover:outline-ink'
  return item.sequence
    ? <a className={look} href={link('frames', { sequence: item.sequence, frame: item.index ?? 0 })} aria-label={named(t().pictures.openFrame(item.name))}>{inside}</a>
    : <button className={look} onClick={onOpen} aria-label={named(t().pictures.open(item.name))}>{inside}</button>
}

function Viewer({ items, index, onIndex, boxes }: { items: Item[]; index: number | null; onIndex: (i: number | null) => void; boxes: boolean }) {
  const say = t().pictures
  const item = index === null ? undefined : items[index]
  const move = (by: number) => { if (index !== null && items[index + by]) onIndex(index + by) }
  return (
    <Dialog.Root open={!!item} onOpenChange={(open) => !open && onIndex(null)}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-20 bg-black/70" />
        {item && (
          <Dialog.Content aria-describedby={undefined} onKeyDown={(e) => { if (e.key === 'ArrowLeft') move(-1); if (e.key === 'ArrowRight') move(1) }}
            className="fixed inset-0 z-20 m-auto h-fit max-h-dvh w-[min(1180px,calc(100vw-32px))] overflow-y-auto rounded-xl border border-line bg-surface outline-none">
            <Shot key={item.name} item={item} boxes={boxes} stroke={2} />
            <div className="flex flex-wrap items-start justify-between gap-4 p-4">
              <div className="text-sm">
                <Dialog.Title className="text-[17px] font-medium">{objects(item) || say.noObjects}</Dialog.Title>
                <p className="mt-1 text-ink-2">
                  {[item.timeofday && (say.times[item.timeofday] ?? item.timeofday), item.weather && (say.weathers[item.weather] ?? item.weather), ...scores(item)].filter(Boolean).join(', ')}
                </p>
                <p className="mt-1 font-mono text-[13px] text-ink-2">{item.name}</p>
              </div>
              <div className="flex gap-1">
                <button className={BUTTON} aria-label={say.previous} disabled={!index} onClick={() => move(-1)}><ChevronLeft size={16} strokeWidth={1.5} aria-hidden /></button>
                <button className={BUTTON} aria-label={say.next} disabled={index === items.length - 1} onClick={() => move(1)}><ChevronRight size={16} strokeWidth={1.5} aria-hidden /></button>
                <Dialog.Close className={BUTTON}>{t().close}</Dialog.Close>
              </div>
            </div>
          </Dialog.Content>
        )}
      </Dialog.Portal>
    </Dialog.Root>
  )
}
