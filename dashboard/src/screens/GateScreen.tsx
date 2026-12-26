import { useApi, type Gate } from '../api'
import { conditions } from '../gate'
import { day, number, signed } from '../format'
import { IntervalChart } from '../parts/IntervalChart'
import { Choice, Loaded, Mark, Panel, RunId, Section, Table, Title } from '../parts/basics'
import { go, link } from '../route'

const STATE = { good: 'Đạt', bad: 'Chưa đạt', none: 'Không có số đo' }

export function GateScreen({ query }: { query: URLSearchParams }) {
  const state = useApi<Gate[]>('/api/gates')
  return (
    <>
      <Title note="Một model mới chỉ được thay model đang chạy khi đạt mọi điều kiện. Việc đưa lên chạy do người quản lý làm bằng dòng lệnh, không làm ở đây.">Cổng duyệt</Title>
      <Loaded state={state}>
        {(gates) => {
          const gate = gates.find((g) => g.run === query.get('lan')) ?? gates[0]
          return gate ? <One gate={gate} gates={gates} /> : <Panel className="p-4"><Mark kind="none">Chưa có lần duyệt nào</Mark></Panel>
        }}
      </Loaded>
    </>
  )
}

function One({ gate, gates }: { gate: Gate; gates: Gate[] }) {
  const rows = conditions(gate)
  const failed = rows.filter((r) => r.kind === 'bad').length
  const mean = gate.pairs.reduce((s, p) => s + p.gain_pp, 0) / (gate.pairs.length || 1)
  return (
    <>
      {gates.length > 1 && (
        <div className="mb-6"><Choice label="Lần duyệt" value={gate.run} onChange={(run) => go(link('cong-duyet', { lan: run }))} options={gates.map((g) => [g.run, day(g.time)])} /></div>
      )}
      <Section title={gate.decision === 'eligible' ? 'Đủ điều kiện' : `Từ chối, ${failed} điều kiện chưa đạt`} aside={<RunId id={gate.run} />}>
        <Table caption="Các điều kiện của cổng duyệt" head={['Điều kiện', 'Cần', 'Đo được', 'Kết quả']}
          rows={rows.map((r) => [<span className="font-medium">{r.name}</span>, <span className="text-ink-2">{r.needed}</span>, r.found.map((f) => <span key={f} className="block">{f}</span>), <span className="whitespace-nowrap"><Mark kind={r.kind}>{STATE[r.kind]}</Mark></span>])} />
      </Section>
      {gate.pairs.length > 0 && (
        <Section title="Model mới hơn model cũ bao nhiêu" note={`Đo trên ${gate.split}${gate.interval_pp ? `, khoảng tin cậy lấy mẫu lại theo ${gate.interval_pp.drives} chuyến xe` : ''}`}>
          <Panel className="mb-4">
            <IntervalChart needed={0.5} note="Thay đổi mAP50 của từng seed so với model cũ"
              rows={[{ name: 'Thêm ảnh khó', points: gate.pairs.map((p) => ({ label: `Seed ${p.seed}`, value: p.gain_pp })), mean, low: gate.interval_pp?.low ?? null, high: gate.interval_pp?.high ?? null }]} />
          </Panel>
          <Table caption="mAP50 của từng cặp model" head={['Seed', 'Model cũ', 'Model mới', 'Thay đổi', 'Lần chạy model mới']}
            rows={gate.pairs.map((p) => [p.seed, `${number(p.baseline_map50 * 100, 2)}%`, `${number(p.candidate_map50 * 100, 2)}%`, `${signed(p.gain_pp)} điểm`, <RunId id={p.candidate_run} />])} />
        </Section>
      )}
    </>
  )
}
