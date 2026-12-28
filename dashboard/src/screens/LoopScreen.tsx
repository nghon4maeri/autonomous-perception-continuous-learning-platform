import { ArrowRight, Check, X } from 'lucide-react'
import { useApi, type Frame, type Overview, type QueuePage } from '../api'
import { conditions } from '../gate'
import { day, label, mainReason, number, percent, signed, strategy } from '../format'
import { t } from '../i18n'
import { Camera } from '../parts/Camera'
import { Fit, Loaded, Mark, Page, Panel, RunId, Section, Title } from '../parts/basics'
import { link } from '../route'

type Step = { name: string; kind: 'good' | 'bad' | 'none'; state: string; detail: string; run?: string; time?: number; to?: string }

export function steps({ queues, teachers, comparison, gate }: Overview): Step[] {
  const say = t().loop
  const queue = [...queues].sort((a, b) => b.time - a.time)[0], teacher = teachers[0]
  const better = comparison?.verdicts.some((v) => v.better)
  return [
    queue
      ? { name: say.pick, kind: 'good', state: say.sets(number(queues.length)), detail: say.newest(queue.dataset), run: queue.run, time: queue.time, to: link('pictures') }
      : { name: say.pick, kind: 'none', state: say.nothing, detail: say.noSets },
    teacher
      ? { name: say.label, kind: teacher.usable ? 'good' : 'bad', state: teacher.usable ? say.teacherGood : say.teacherBad, run: teacher.run, time: teacher.time, detail: weakness(teacher) }
      : { name: say.label, kind: 'none', state: say.nothing, detail: say.noTeacher },
    comparison
      ? { name: say.compare, kind: better ? 'good' : 'bad', state: better ? say.better : say.notBetter,
          detail: comparison.verdicts.map((v) => `${strategy(v.strategy)} ${t().points(signed(v.mean_pp))}`).join(', '), run: comparison.run }
      : { name: say.compare, kind: 'none', state: say.noComparison, detail: say.noComparisonWhy },
    gate
      ? { name: say.gate, kind: gate.decision === 'eligible' ? 'good' : 'bad', state: gate.decision === 'eligible' ? say.eligible : say.rejected, run: gate.run, time: gate.time, to: link('gate'),
          detail: gate.decision === 'eligible' ? say.mayPromote : t().gate.failed(conditions(gate).filter((c) => c.kind === 'bad').length) }
      : { name: say.gate, kind: 'none', state: say.notRun, detail: say.noModel },
  ]
}

/** The rule is in src/platform/labeling/auto_label.py: enough labels are right, and enough objects are labelled or painted over. */
function weakness({ model, quality, limits }: Overview['teachers'][number]): string {
  const say = t().loop
  const low = ([[say.precision, 'precision', limits.min_precision], [say.covered, 'covered', limits.min_covered]] as const).flatMap(([name, key, least]) => {
    const weak = Object.entries(quality).filter(([, q]) => !(q[key] >= least)).map(([c, q]) => `${label(c)} ${percent(q[key])}`)
    return weak.length ? [say.least(name, weak.join(', '), percent(least, 0))] : []
  })
  return [model, ...(low.length ? low : [say.teacherFine])].join('. ')
}

const SIGNS = { good: [Check, 'border-good text-good'], bad: [X, 'border-bad text-bad'], none: [null, 'border-ink-2 border-dashed'] } as const

/** The way of a model as a road with stations. Behind a station that is not passed the road is broken. */
function Road({ data }: { data: Overview }) {
  return (
    <ol className="mb-8 grid shrink-0 lg:mb-6 lg:grid-cols-4">
      {steps(data).map((s, i, all) => {
        const [Icon, tone] = SIGNS[s.kind]
        return (
          <li key={s.name} className="relative pb-8 pl-12 last:pb-0 lg:pt-10 lg:pr-6 lg:pb-0 lg:pl-0">
            {i < all.length - 1 && (
              <span aria-hidden className={`absolute top-8 bottom-0 left-[15px] border-l-2 lg:top-[15px] lg:right-0 lg:bottom-auto lg:left-8 lg:border-t-2 lg:border-l-0 ${s.kind === 'good' ? 'border-good' : 'border-dashed border-grid'}`} />
            )}
            <span aria-hidden className={`absolute top-0 left-0 flex size-8 items-center justify-center rounded-full border-2 bg-plane ${tone}`}>{Icon && <Icon size={16} strokeWidth={2} />}</span>
            <h2 className="text-sm text-ink-2">{s.name}</h2>
            <p className="mt-0.5 text-[17px] leading-snug font-medium text-balance">{s.state}</p>
            <p className="mt-1 text-sm text-ink-2">{s.detail}</p>
            <p className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-ink-2">
              {s.time && <time>{day(s.time)}</time>}
              {s.run && <RunId id={s.run} />}
              {s.to && <a href={s.to} aria-label={t().loop.open(s.name)} className="inline-flex size-6 items-center justify-center rounded text-link transition-colors hover:bg-sunken"><ArrowRight size={16} strokeWidth={1.5} aria-hidden /></a>}
            </p>
          </li>
        )
      })}
    </ol>
  )
}

function Unusual() {
  const queue = useApi<QueuePage>('/api/queues/kitti_tracking/log')
  const first = queue.data?.items[0]
  const frame = useApi<Frame>(first ? `/api/frames/${first.sequence}/${first.index}` : null)
  if (!first || !frame.data) return null // an extra: the screen is complete without it
  const f = frame.data, say = t().loop
  return (
    <Section className="max-lg:mb-8 lg:flex lg:min-h-[220px] lg:flex-col" title={say.unusual} note={say.unusualNote(number(first.score ?? 0, 2), f.sequence, f.frame, mainReason(first.signals))}
      aside={<a className="text-sm text-link hover:underline" href={link('frames', { sequence: f.sequence, frame: f.index })}>{say.openFrame}</a>}>
      <Fit ratio={f.width / f.height}><Camera frame={f} picture={first.picture} /></Fit>
    </Section>
  )
}

export function LoopScreen(_: { query: URLSearchParams }) {
  const state = useApi<Overview>('/api/overview')
  const say = t().loop
  return (
    <Page>
      <Loaded state={state}>
        {(data) => (
          <>
            <Title note={say.note}>{say.title[data.gate?.decision ?? 'none']}</Title>
            <Road data={data} />
            <div className="lg:grid lg:min-h-0 lg:flex-1 lg:grid-cols-[minmax(0,1fr)_216px] lg:gap-6">
            <div className="lg:grid lg:min-h-0"><Unusual /></div>
            <Section title={say.services}>
              <Panel>
                <ul className="grid grid-cols-2 gap-x-6 gap-y-3 p-4 text-sm sm:grid-cols-3 lg:grid-cols-1 lg:gap-y-0 lg:px-3 lg:py-1.5">
                  {data.services.map((s) => {
                    const name = say.serviceNames[s.name] ?? s.name
                    return (
                      <li key={s.name} className="lg:flex lg:h-8 lg:items-center lg:justify-between">
                        {s.page && s.up ? <a className="text-link hover:underline" href={s.page} target="_blank" rel="noreferrer">{name}</a> : name}
                        <span className="block text-[13px]"><Mark kind={s.up ? 'good' : 'none'}>{s.up ? say.up : say.down}</Mark></span>
                      </li>
                    )
                  })}
                </ul>
              </Panel>
            </Section>
            </div>
          </>
        )}
      </Loaded>
    </Page>
  )
}
