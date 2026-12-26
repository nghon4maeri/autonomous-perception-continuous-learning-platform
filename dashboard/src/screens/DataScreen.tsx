import { useApi, type Dataset, type Datasets } from '../api'
import { number, percent } from '../format'
import { t } from '../i18n'
import { Loaded, Mark, Page, Section, Title } from '../parts/basics'
import { link } from '../route'

const FILL: Record<string, string> = { train: 'bg-ink-2', val: 'bg-link' }

export function DataScreen(_: { query: URLSearchParams }) {
  const state = useApi<Datasets>('/api/datasets')
  const say = t().data
  return (
    <Page>
      <Title note={say.note}>{t().nav.data}</Title>
      <Loaded state={state}>
        {({ datasets, sequences }) => (
          <div className="lg:grid lg:grid-cols-2 lg:gap-x-10">
            <div className="lg:flex lg:flex-col lg:gap-6">{datasets.map((d) => <Split key={d.id} dataset={d} />)}</div>
            {sequences.length > 0 && <Sequences sequences={sequences} />}
          </div>
        )}
      </Loaded>
    </Page>
  )
}

function Split({ dataset: d }: { dataset: Dataset }) {
  const say = t().data
  const text = say.sets[d.id] ?? { name: d.id, use: '', unit: '', rule: '' }
  const all = d.splits.reduce((s, x) => s + x.pictures, 0) || 1
  return (
    <Section title={text.name} note={`${text.use}. ${text.rule}`}
      aside={<span className="text-sm"><Mark kind={d.shared ? 'wait' : 'good'}>{d.shared ? say.shared(number(d.shared), text.unit) : say.separate(text.unit)}</Mark></span>}>
      <ul className="flex gap-0.5">
        {d.splits.map((s) => (
          <li key={s.name} className="min-w-36" style={{ flexGrow: s.pictures, flexBasis: 0 }}>
            <div className={`h-3 rounded-xs ${FILL[s.name] ?? 'bg-ink-2'}`} aria-hidden />
            <h3 className="mt-1.5 text-sm font-medium">{t().splits[s.name] ?? s.name} <span className="font-normal text-ink-2">{percent(s.pictures / all)}</span></h3>
            <p className="text-[13px]">{say.pictures(number(s.pictures))}<span className="text-ink-2">, {say.groups(number(s.groups), text.unit)}{s.night !== undefined && `, ${say.night(percent(s.night / (s.pictures || 1), 0))}`}</span></p>
            {s.hash && <p className="font-mono text-xs break-all text-ink-2" title={say.hash}>{s.hash}</p>}
          </li>
        ))}
      </ul>
    </Section>
  )
}

function Sequences({ sequences }: { sequences: Datasets['sequences'] }) {
  const say = t().data
  const longest = Math.max(...sequences.map((s) => s.frames), 1)
  return (
    <Section title={say.sequences} note={say.sequencesNote}>
      <div className="grid gap-x-8 gap-y-6 lg:grid-cols-2">
        {['train', 'val'].map((split) => (
          <div key={split}>
            <h3 className="mb-2 text-sm font-medium">{t().splits[split]}</h3>
            <ul>
              {sequences.filter((s) => s.split === split).map((s) => (
                <li key={s.name}>
                  <a href={link('frames', { sequence: s.name, frame: 0 })} aria-label={say.open(s.name, number(s.frames))}
                    className="-mx-2 grid h-6 grid-cols-[40px_minmax(0,1fr)_48px] items-center gap-2 rounded px-2 text-[13px] transition-colors hover:bg-sunken">
                    <span className="font-mono">{s.name}</span>
                    <span className={`h-2 rounded-xs ${FILL[split]}`} style={{ width: `${(s.frames / longest) * 100}%` }} />
                    <span className="text-right text-ink-2 tabular-nums">{number(s.frames)}</span>
                  </a>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </Section>
  )
}
