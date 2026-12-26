import { useApi, type Datasets } from '../api'
import { number } from '../format'
import { Loaded, Mark, Section, Table, Title } from '../parts/basics'
import { link } from '../route'

const SPLIT: Record<string, string> = { train: 'Huấn luyện', val: 'Kiểm tra' }

export function DatasetsScreen(_: { query: URLSearchParams }) {
  const state = useApi<Datasets>('/api/datasets')
  return (
    <>
      <Title note="Ảnh quay liền nhau gần giống hệt nhau. Nếu chúng nằm ở cả tập huấn luyện và tập kiểm tra thì điểm số không đáng tin, nên luôn chia theo cả chuyến quay.">Dữ liệu</Title>
      <Loaded state={state}>
        {({ datasets, sequences }) => (
          <>
            {datasets.map((d) => {
              const night = d.splits.some((s) => s.night !== undefined)
              return (
              <Section key={d.name} title={d.name} note={`${d.use}. ${d.rule}`}
                aside={<span className="text-sm"><Mark kind={d.shared ? 'wait' : 'good'}>{d.shared ? `${number(d.shared)} ${d.unit} có ảnh ở cả hai tập` : `Không ${d.unit} nào ở cả hai tập`}</Mark></span>}>
                <Table caption={`Các tập của ${d.name}`} head={['Tập', 'Số ảnh', `Số ${d.unit}`, ...(night ? ['Ảnh ban đêm'] : []), 'Mã của cách chia']}
                  rows={d.splits.map((s) => [SPLIT[s.name] ?? s.name, number(s.pictures), number(s.groups), ...(night ? [`${number(((s.night ?? 0) / s.pictures) * 100)}%`] : []), s.hash ? <code className="font-mono text-[13px]">{s.hash}</code> : <span className="text-ink-2">Chưa tính</span>])} />
              </Section>
              )
            })}
            <Section title="Các chuỗi của KITTI tracking" note="Bấm vào một chuỗi để xem từng khung hình">
              {['train', 'val'].map((split) => (
                <div key={split} className="mb-4 grid gap-2 sm:grid-cols-[120px_1fr]">
                  <h3 className="pt-1.5 text-sm text-ink-2">{SPLIT[split]}</h3>
                  <ul className="flex flex-wrap gap-2">
                    {sequences.filter((s) => s.split === split).map((s) => (
                      <li key={s.name}><a href={link('khung-hinh', { chuoi: s.name, khung: 0 })} className="inline-flex h-9 items-center rounded-lg border border-line bg-surface px-3 font-mono text-[13px] transition-colors hover:bg-sunken">{s.name}</a></li>
                    ))}
                  </ul>
                </div>
              ))}
            </Section>
          </>
        )}
      </Loaded>
    </>
  )
}
