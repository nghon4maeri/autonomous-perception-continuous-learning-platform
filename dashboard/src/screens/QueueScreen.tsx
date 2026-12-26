import { useState } from 'react'
import { useApi, type Item, type Queue, type QueuePage } from '../api'
import { day, label, number, strategy } from '../format'
import { Loaded, Mark, Panel, RunId, Section, Title } from '../parts/basics'
import { go, link } from '../route'

const TIME: Record<string, string> = { night: 'Đêm', daytime: 'Ngày', 'dawn/dusk': 'Chạng vạng' }
const share = (part: number | undefined, all: number) => (part === undefined ? '' : `${number((part / all) * 100, 1)}%`)

export function QueueScreen({ query }: { query: URLSearchParams }) {
  const state = useApi<Queue[]>('/api/queues')
  return (
    <>
      <Title note="Mỗi cách chọn lấy ra một bộ ảnh để model học thêm. Chọn ngẫu nhiên là mốc để so.">Ảnh để học</Title>
      <Loaded state={state}>
        {(queues) => {
          const chosen = queues.find((q) => q.id === query.get('bo')) ?? queues.find((q) => q.strategy === 'instability') ?? queues[0]
          if (!chosen) return <Panel className="p-4"><Mark kind="none">Chưa có bộ ảnh nào</Mark></Panel>
          return (
            <>
              <Section title="Các bộ ảnh">
                <Panel className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <caption className="sr-only">Các bộ ảnh và thành phần của chúng</caption>
                    <thead className="border-b border-line text-ink-2">
                      <tr>{['Cách chọn', 'Bộ dữ liệu', 'Số ảnh', 'Ban đêm', 'Mưa, tuyết', 'Người đi bộ', 'Nguồn quay'].map((h, i) => <th key={h} scope="col" className={`px-4 py-2 font-medium ${i > 1 ? 'text-right' : ''}`}>{h}</th>)}</tr>
                    </thead>
                    <tbody>
                      {queues.map((q) => (
                        <tr key={q.id} className={`border-b border-line last:border-0 ${q === chosen ? 'bg-sunken' : ''}`}>
                          <td className="px-4 py-2"><a href={link('anh-de-hoc', { bo: q.id })} aria-current={q === chosen ? 'true' : undefined} className={q === chosen ? 'font-medium' : 'text-link hover:underline'}>{strategy(q.strategy)}</a></td>
                          <td className="px-4 py-2 text-ink-2">{q.dataset}</td>
                          {[number(q.count), share(q.content.night, q.count), share(q.content.rain_or_snow, q.count), q.content.boxes_Pedestrian === undefined ? '' : number(q.content.boxes_Pedestrian), number(q.content.recordings ?? q.content.sequences ?? 0)]
                            .map((v, i) => <td key={i} className="px-4 py-2 text-right">{v || <span className="text-ink-2">Không ghi</span>}</td>)}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Panel>
              </Section>
              <Pictures key={chosen.id} queue={chosen} page={Math.max(Number(query.get('trang') ?? 1) || 1, 1)} />
            </>
          )
        }}
      </Loaded>
    </>
  )
}

function Pictures({ queue, page }: { queue: Queue; page: number }) {
  const state = useApi<QueuePage>(`/api/queues/${queue.id}?page=${page - 1}`)
  const button = 'inline-flex h-9 items-center rounded-lg border border-line bg-surface px-3 transition-colors hover:bg-sunken disabled:opacity-40'
  const turn = (to: number) => go(link('anh-de-hoc', { bo: queue.id, trang: to }))
  return (
    <Section title={strategy(queue.strategy)} aside={<span className="flex items-center gap-3 text-sm text-ink-2"><time>{day(queue.time)}</time><RunId id={queue.run} /></span>}
      note={queue.strategy === 'instability' ? 'Điểm lúng túng cao khi model đổi ý giữa ảnh gốc và ảnh lật ngang' : queue.strategy === 'novelty_diversity' ? 'Điểm mới cao khi ảnh khác xa những ảnh đã có' : undefined}>
      <Loaded state={state}>
        {(data) => (
          <>
            <ul className="grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-x-4 gap-y-6">{data.items.map((i) => <Picture key={i.name} item={i} />)}</ul>
            <nav aria-label="Trang" className="mt-6 flex items-center gap-3 text-sm">
              <button className={button} disabled={page <= 1} onClick={() => turn(page - 1)}>Trang trước</button>
              <span className="text-ink-2">Trang {page} trên {data.pages}</span>
              <button className={button} disabled={page >= data.pages} onClick={() => turn(page + 1)}>Trang sau</button>
            </nav>
          </>
        )}
      </Loaded>
    </Section>
  )
}

function Picture({ item }: { item: Item }) {
  const [missing, setMissing] = useState(false)
  const scores = [['Lúng túng', item.instability], ['Mới', item.novelty], ['Khó', item.score]].filter((s): s is [string, number] => typeof s[1] === 'number')
  const objects = Object.entries(item.objects ?? {}).map(([c, n]) => `${n} ${label(c).toLowerCase()}`).join(', ')
  const image = missing
    ? <span className="flex h-full items-center justify-center text-sm text-ink-2">Ảnh không có trên máy này</span>
    : <img src={item.picture} alt={`Ảnh ${item.name}${objects ? `: ${objects}` : ''}`} loading="lazy" decoding="async" onError={() => setMissing(true)} className="h-full w-full object-cover" />
  return (
    <li>
      <div className="aspect-video overflow-hidden rounded-xl border border-line bg-sunken">
        {item.sequence ? <a href={link('khung-hinh', { chuoi: item.sequence, khung: item.index ?? 0 })} aria-label={`Mở khung hình ${item.name}`}>{image}</a> : image}
      </div>
      <p className="mt-2 flex justify-between gap-2 text-sm"><span>{scores.map(([n, v]) => `${n} ${number(v, 2)}`).join(', ')}</span><span className="text-ink-2">{item.timeofday && (TIME[item.timeofday] ?? '')}</span></p>
      <p className="text-sm text-ink-2">{objects || (item.sequence ? `Chuỗi ${item.name}` : 'Không có vật thể')}</p>
    </li>
  )
}
