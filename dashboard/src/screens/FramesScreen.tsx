import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useState } from 'react'
import { useApi, type Datasets, type Frame } from '../api'
import { colour, label, number } from '../format'
import { Bev } from '../parts/Bev'
import { Camera } from '../parts/Camera'
import { Loaded, Mark, Panel, Tick, Title } from '../parts/basics'
import { go, link } from '../route'

const SPLIT: Record<string, string> = { train: 'tập huấn luyện', val: 'tập kiểm tra' }

export function FramesScreen({ query }: { query: URLSearchParams }) {
  const lists = useApi<Datasets>('/api/datasets')
  const sequence = query.get('chuoi') ?? '0001'
  const asked = Number(query.get('khung') ?? 0)
  const index = Number.isInteger(asked) && asked >= 0 ? asked : 0
  const state = useApi<Frame>(`/api/frames/${encodeURIComponent(sequence)}/${index}`)
  const [labels, setLabels] = useState(true)
  const [model, setModel] = useState(false)
  const [chosen, setChosen] = useState<string | null>(null)
  const last = (state.data?.count ?? 1) - 1
  const open = (s: string, i: number) => go(link('khung-hinh', { chuoi: s, khung: i }), true)
  const move = (by: number) => open(sequence, Math.min(Math.max(index + by, 0), last))
  const button = 'inline-flex size-9 items-center justify-center rounded-lg border border-line bg-surface transition-colors hover:bg-sunken disabled:opacity-40'
  return (
    <>
      <Title note="Camera trước và nhìn từ trên xuống của cùng một thời điểm">Khung hình</Title>
      <div className="mb-4 flex flex-wrap items-center gap-x-4 gap-y-2">
        <label className="inline-flex items-center gap-2 text-sm">
          Chuỗi
          <select value={sequence} onChange={(e) => open(e.target.value, 0)} className="h-9 rounded-lg border border-line bg-surface px-2 font-mono">
            {(lists.data?.sequences ?? [{ name: sequence, split: '' }]).map((s) => <option key={s.name}>{s.name}</option>)}
          </select>
        </label>
        <div className="flex min-w-64 flex-1 items-center gap-2">
          <button className={button} aria-label="Khung trước" disabled={index <= 0} onClick={() => move(-1)}><ChevronLeft size={16} strokeWidth={1.5} aria-hidden /></button>
          <input type="range" aria-label="Khung hình" min={0} max={last} value={Math.min(index, last)} onChange={(e) => open(sequence, Number(e.target.value))} className="h-9 min-w-0 flex-1" />
          <button className={button} aria-label="Khung sau" disabled={index >= last} onClick={() => move(1)}><ChevronRight size={16} strokeWidth={1.5} aria-hidden /></button>
          <span className="w-24 text-right font-mono text-[13px] text-ink-2">{index} / {last}</span>
        </div>
        <Tick checked={labels} onChange={setLabels}>Nhãn</Tick>
        <Tick checked={model} onChange={setModel} disabled={!state.data?.detections}>Model tìm thấy (nét đứt)</Tick>
      </div>
      <Loaded state={state}>
        {(f) => {
          const near = [...f.objects].sort((a, b) => distance(a.box3d) - distance(b.box3d))
          return (
            <>
              <Camera frame={f} picture={`/api/pictures/kitti_tracking/${f.sequence}/${f.index}`} labels={labels} model={model} chosen={chosen} onChoose={setChosen} />
              <p className="mt-2 mb-6 text-sm text-ink-2">
                Chuỗi {f.sequence} thuộc {SPLIT[f.split] ?? f.split}{!f.detections && '. Để xem model tìm thấy gì, khởi động máy chủ với --onnx'}
              </p>
              <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
                <figure>
                  <Bev frame={f} chosen={chosen} onChoose={setChosen} />
                  <figcaption className="mt-2 text-sm text-ink-2">Hệ tọa độ của xe: phía trước hướng lên. Vùng xám là tầm nhìn của camera</figcaption>
                </figure>
                <Panel className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <caption className="sr-only">Vật thể có nhãn, gần nhất trước</caption>
                    <thead className="border-b border-line text-ink-2">
                      <tr>{['Mã', 'Loại', 'Cách xe', 'Trước', 'Trái', 'Dài × rộng'].map((h, i) => <th key={h} scope="col" className={`px-4 py-2 font-medium ${i > 1 ? 'text-right' : ''}`}>{h}</th>)}</tr>
                    </thead>
                    <tbody>
                      {near.map((o) => (
                        <tr key={o.track_id} onMouseEnter={() => setChosen(o.track_id)} onMouseLeave={() => setChosen(null)} className={`border-b border-line last:border-0 ${chosen === o.track_id ? 'bg-sunken' : ''}`}>
                          <td className="px-4 py-2 font-mono text-[13px]">{o.track_id}</td>
                          <td className="px-4 py-2 whitespace-nowrap"><span className="mr-2 inline-block size-2 rounded-full" style={{ background: colour(o.class) }} />{label(o.class)}</td>
                          {o.box3d
                            ? [`${number(distance(o.box3d), 1)} m`, number(o.box3d.x, 1), number(o.box3d.y, 1), `${number(o.box3d.length, 1)} × ${number(o.box3d.width, 1)}`].map((v, i) => <td key={i} className="px-4 py-2 text-right whitespace-nowrap">{v}</td>)
                            : <td colSpan={4} className="px-4 py-2 text-right text-ink-2">Không có hộp 3D</td>}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {!near.length && <p className="p-4 text-sm"><Mark kind="none">Khung này không có vật thể nào được gán nhãn</Mark></p>}
                </Panel>
              </div>
            </>
          )
        }}
      </Loaded>
    </>
  )
}

const distance = (b: { x: number; y: number } | null) => (b ? Math.hypot(b.x, b.y) : Infinity)
