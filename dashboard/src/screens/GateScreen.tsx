import { useApi, type Gate } from '../api'
import { conditions } from '../gate'
import { day, percent, signed } from '../format'
import { t } from '../i18n'
import { IntervalChart } from '../parts/IntervalChart'
import { Choice, Loaded, Mark, Page, Panel, RunId, Section, Table, Title } from '../parts/basics'
import { go, link } from '../route'

export function GateScreen({ query }: { query: URLSearchParams }) {
  const state = useApi<Gate[]>('/api/gates')
  return (
    <Page>
      <Loaded state={state}>
        {(gates) => {
          const gate = gates.find((g) => g.run === query.get('run')) ?? gates[0]
          return gate ? <One gate={gate} gates={gates} /> : <><Title note={t().gate.note}>{t().nav.gate}</Title><Panel className="p-4"><Mark kind="none">{t().gate.none}</Mark></Panel></>
        }}
      </Loaded>
    </Page>
  )
}

function One({ gate, gates }: { gate: Gate; gates: Gate[] }) {
  const say = t().gate
  const rows = conditions(gate)
  const mean = gate.pairs.reduce((s, p) => s + p.gain_pp, 0) / (gate.pairs.length || 1)
  return (
    <>
      <Title note={say.note} aside={(
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[13px] text-ink-2">
          {gates.length > 1
            ? <Choice label={say.attempt} value={gate.run} onChange={(run) => go(link('gate', { run }))} options={gates.map((g) => [g.run, day(g.time)])} />
            : <time>{day(gate.time)}</time>}
          <RunId id={gate.run} />
        </div>
      )}>{gate.decision === 'eligible' ? say.eligible : say.rejected(rows.filter((r) => r.kind === 'bad').length)}</Title>
      <div className="grid grid-cols-[minmax(0,1fr)] items-start gap-x-6 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        <Section title={say.conditions}>
          <Panel>
            <ul>
              {rows.map((r, i) => (
                <li key={`${r.id}${i}`} className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 border-b border-line px-4 py-2 text-sm last:border-0 sm:grid-cols-[150px_minmax(0,1fr)_96px]">
                  <h3 className="font-medium">{say.names[r.id]}</h3>
                  <span className="whitespace-nowrap sm:order-last"><Mark kind={r.kind}>{say.states[r.kind]}</Mark></span>
                  <div className="max-sm:col-span-2">
                    {r.found.map((f) => <p key={f}>{f}</p>)}
                    {say.needed[r.id] && <p className="text-ink-2">{say.needs(say.needed[r.id])}</p>}
                  </div>
                </li>
              ))}
            </ul>
          </Panel>
        </Section>
        {gate.pairs.length > 0 && (
          <Section title={say.howMuch} note={say.measuredOn(gate.split, gate.interval_pp?.drives)}>
            <Panel className="mb-4">
              <IntervalChart needed={0.5} note={say.chart}
                rows={[{ name: say.added, points: gate.pairs.map((p) => ({ label: `Seed ${p.seed}`, value: p.gain_pp })), mean, low: gate.interval_pp?.low ?? null, high: gate.interval_pp?.high ?? null }]} />
            </Panel>
            <Table caption={say.table} head={say.head}
              rows={gate.pairs.map((p) => [p.seed, percent(p.baseline_map50, 2), percent(p.candidate_map50, 2), t().points(signed(p.gain_pp)), <RunId id={p.candidate_run} />])} />
          </Section>
        )}
      </div>
    </>
  )
}
