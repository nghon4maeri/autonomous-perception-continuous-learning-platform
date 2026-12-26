import { ArrowRight } from 'lucide-react'
import type { ReactNode } from 'react'
import { useApi, type Frame, type Overview, type QueuePage } from '../api'
import { conditions } from '../gate'
import { day, label, number, signed, strategy } from '../format'
import { Camera } from '../parts/Camera'
import { Loaded, Mark, Panel, RunId, Section, Title } from '../parts/basics'
import { link } from '../route'

type Step = { name: string; kind: 'good' | 'bad' | 'none'; state: string; detail: ReactNode; run?: string; time?: number; to?: string }

export function steps({ queues, teachers, comparison, gate }: Overview): Step[] {
  const queue = [...queues].sort((a, b) => b.time - a.time)[0], teacher = teachers[0]
  const failed = gate ? conditions(gate).filter((c) => c.kind === 'bad').length : 0
  return [
    queue
      ? { name: 'Chọn ảnh', kind: 'good', state: `${number(queues.length)} bộ ảnh`, detail: `Bộ mới nhất lấy từ ${queue.dataset}`, run: queue.run, time: queue.time, to: link('anh-de-hoc') }
      : { name: 'Chọn ảnh', kind: 'none', state: 'Chưa có', detail: 'Chưa có bộ ảnh nào' },
    teacher
      ? { name: 'Gán nhãn tự động', kind: teacher.usable ? 'good' : 'bad', state: teacher.usable ? 'Model thầy đủ tốt để gán nhãn' : 'Model thầy chưa đủ tốt để gán nhãn', run: teacher.run, time: teacher.time,
          detail: weakness(teacher) }
      : { name: 'Gán nhãn tự động', kind: 'none', state: 'Chưa có', detail: 'Chưa đo model thầy nào' },
    comparison
      ? { name: 'So các cách chọn', kind: comparison.verdicts.some((v) => v.better) ? 'good' : 'bad', state: comparison.verdicts.some((v) => v.better) ? 'Có cách tốt hơn ngẫu nhiên' : 'Chưa cách nào được chứng minh là hơn ngẫu nhiên',
          detail: comparison.verdicts.map((v) => `${strategy(v.strategy)} ${signed(v.mean_pp)} điểm`).join(', '), run: comparison.run }
      : { name: 'So các cách chọn', kind: 'none', state: 'Chưa có kết quả', detail: 'Cần huấn luyện xong mọi seed của từng cách chọn' },
    gate
      ? { name: 'Cổng duyệt', kind: gate.decision === 'eligible' ? 'good' : 'bad', state: gate.decision === 'eligible' ? 'Đủ điều kiện' : 'Từ chối', run: gate.run, time: gate.time, to: link('cong-duyet'),
          detail: gate.decision === 'eligible' ? 'Người quản lý có thể đưa model lên chạy' : `${failed} điều kiện chưa đạt` }
      : { name: 'Cổng duyệt', kind: 'none', state: 'Chưa chạy', detail: 'Chưa có model nào được xét' },
  ]
}

/** The rule is in src/platform/labeling/auto_label.py: enough labels are right, and enough objects are labelled or painted over. */
function weakness({ model, quality, limits }: Overview['teachers'][number]): string {
  const low = ([['Nhãn đúng', 'precision', limits.min_precision], ['Vật có nhãn hoặc được che', 'covered', limits.min_covered]] as const).flatMap(([name, key, least]) => {
    const weak = Object.entries(quality).filter(([, q]) => !(q[key] >= least)).map(([c, q]) => `${label(c)} ${number(q[key] * 100, 1)}%`)
    return weak.length ? [`${name}: ${weak.join(', ')}, cần ${number(least * 100)}%`] : []
  })
  return [model, ...(low.length ? low : ['Đạt ở mọi loại vật thể'])].join('. ')
}

function Hardest() {
  const queue = useApi<QueuePage>('/api/queues/kitti_tracking/log')
  const first = queue.data?.items[0]
  const frame = useApi<Frame>(first ? `/api/frames/${first.sequence}/${first.index}` : null)
  if (!first || !frame.data) return null // an extra: the screen is complete without it
  const f = frame.data
  return (
    <Section title="Một khung hình khó trong log" aside={<a className="text-sm text-link hover:underline" href={link('khung-hinh', { chuoi: f.sequence, khung: f.index })}>Mở khung hình</a>}
      note={`Điểm khó ${number(first.score ?? 0, 2)}. Chuỗi ${f.sequence}, khung ${f.frame}, ${f.objects.length} vật thể có nhãn`}>
      <Camera frame={f} picture={first.picture} labels model={false} chosen={null} onChoose={() => undefined} />
    </Section>
  )
}

export function LoopScreen(_: { query: URLSearchParams }) {
  const state = useApi<Overview>('/api/overview')
  return (
    <Loaded state={state}>
      {(data) => (
        <>
          <Title note="Từ ảnh khó trên đường đến model được phép thay model đang chạy">Vòng học</Title>
          <div className="grid gap-x-8 xl:grid-cols-[1fr_280px]">
            <Section title="Kết quả mới nhất của từng bước">
              <Panel>
                <ol>
                  {steps(data).map((s, i) => (
                    <li key={s.name} className="grid gap-x-6 gap-y-1 border-b border-line px-4 py-4 last:border-0 sm:grid-cols-[180px_1fr_auto]">
                      <span className="font-medium"><span className="mr-2 font-mono text-[13px] font-normal text-ink-2">{i + 1}</span>{s.name}</span>
                      <span>
                        <Mark kind={s.kind}>{s.state}</Mark>
                        <span className="mt-0.5 block text-sm text-ink-2">{s.detail}</span>
                      </span>
                      <span className="flex items-start gap-3 text-sm text-ink-2 sm:justify-end">
                        {s.time && <time>{day(s.time)}</time>}
                        {s.run && <RunId id={s.run} />}
                        {s.to ? <a href={s.to} aria-label={`Mở ${s.name}`} className="inline-flex size-6 items-center justify-center rounded text-link transition-colors hover:bg-sunken"><ArrowRight size={16} strokeWidth={1.5} aria-hidden /></a> : <span className="size-6" />}
                      </span>
                    </li>
                  ))}
                </ol>
              </Panel>
            </Section>
            <Section title="Dịch vụ trên máy này">
              <Panel>
                <ul className="text-sm">
                  {data.services.map((s) => (
                    <li key={s.name} className="flex h-10 items-center justify-between border-b border-line px-4 last:border-0">
                      {s.page && s.up ? <a className="text-link hover:underline" href={s.page} target="_blank" rel="noreferrer">{s.name}</a> : <span>{s.name}</span>}
                      <Mark kind={s.up ? 'good' : 'none'}>{s.up ? 'Đang chạy' : 'Tắt'}</Mark>
                    </li>
                  ))}
                </ul>
              </Panel>
            </Section>
          </div>
          <Hardest />
        </>
      )}
    </Loaded>
  )
}
