import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test, vi } from 'vitest'
import App from './App'
import type { Frame, Gate, Overview, Queue, QueuePage, Sequence } from './api'
import { conditions } from './gate'
import { mainReason, number, reason, signed } from './format'
import { setLanguage, t } from './i18n'
import { lanes, runs } from './parts/Tracks'
import { link, parse } from './route'
import { steps } from './screens/LoopScreen'
import { fit } from './screens/PicturesScreen'

const gate: Gate = {
  run: 'a'.repeat(32), time: 1798169476059, decision: 'rejected', split: 'KITTI object val (3DOP)',
  reasons: ['label_source dataset_gt: only labels of a person or a checked teacher count', 'seed 42: mAP50 gain -0.42 pp, needs +0.5 pp',
    '95% interval of the gain [-0.64, +1.57] pp includes no gain', 'CARLA scenario: not_run'],
  pairs: [{ seed: '42', baseline_run: 'b', baseline_map50: 0.5439, candidate_run: 'c', candidate_map50: 0.5397, gain_pp: -0.42 },
    { seed: '43', baseline_run: 'd', baseline_map50: 0.5467, candidate_run: 'e', candidate_map50: 0.5557, gain_pp: 0.91 }],
  interval_pp: { low: -0.64, high: 1.57, drives: 45 }, latency: { budget_p99_ms: 20, seeds: { 42: { run: 'l', p99_ms: 11.07 } } },
}
const box3d = { x: 10, y: 2, z: 0, length: 4, width: 2, height: 1.5, yaw: 0, coordinate_frame: 'ego' }
const frame = (index: number): Frame => ({
  sequence: '0001', split: 'train', index, frame: '000005', count: 7, width: 1242, height: 375, focal: 721, detections: null,
  objects: [{ track_id: '4', class: 'Car', box: [1, 2, 30, 40], box3d }, { track_id: '9', class: 'Pedestrian', box: [5, 5, 9, 9], box3d: null }],
})

const tracks: Sequence = { sequence: '0001', split: 'train', count: 7, tracks: [
  { track_id: '4', class: 'Car', frames: [0, 1, 2, 5, 6], distance: [14, 13, 12, 10.2, 9] }, { track_id: '9', class: 'Pedestrian', frames: [5, 6], distance: [null, null] },
  { track_id: '12', class: 'Cyclist', frames: [2, 3], distance: [30, 29] }] }
const sequence = { '/api/sequences/0001': tracks, '/api/datasets': { datasets: [], sequences: [{ name: '0001', split: 'train', frames: 7 }], model: false } }

function serve(answers: Record<string, unknown>) {
  const calls: string[] = []
  vi.stubGlobal('fetch', vi.fn(async (path: string) => {
    calls.push(path)
    const body = answers[path]
    return body === undefined ? Response.json({ error: 'không có' }, { status: 404 }) : Response.json(body)
  }))
  return calls
}

test('numbers are Vietnamese, with a real minus sign', () => {
  expect([number(2000), number(-2.94, 1), signed(0.912), signed(-0.42), signed(0)]).toEqual(['2.000', '−2,9', '+0,91', '−0,42', '0,00'])
})

test('a link keeps its question', () => {
  const { screen: name, query } = parse(link('frames', { sequence: '0001', frame: 5, from: undefined }))
  expect([name, query.get('sequence'), query.get('frame'), query.has('from')]).toEqual(['frames', '0001', '5', false])
})

test('every reason of the gate stands under its condition', () => {
  const kinds = Object.fromEntries(conditions(gate).map((c) => [c.id, c.kind]))
  expect(kinds).toEqual({ fair: 'good', labels: 'bad', gain: 'bad', interval: 'bad', latency: 'good', carla: 'bad' })
})

test('a missing measurement is never shown as passed', () => {
  const old = { ...gate, reasons: [], interval_pp: null, latency: { budget_p99_ms: 20, seeds: { 42: { run: 'l', p99_ms: 11 }, 43: null } } }
  const kinds = Object.fromEntries(conditions(old).map((c) => [c.id, c.kind]))
  expect([kinds.interval, kinds.latency]).toEqual(['none', 'none'])
})

test('a gate without pairs compared nothing', () => {
  expect(conditions({ ...gate, pairs: [], reasons: [] })[0]).toMatchObject({ kind: 'none' })
})

test('an unknown reason is shown as it is', () => {
  const rows = conditions({ ...gate, reasons: ['the moon is full'] })
  expect(rows.at(-1)).toMatchObject({ kind: 'bad', found: ['the moon is full'] })
  expect(reason('the moon is full')).toBe('the moon is full')
})

test('the loop says what is missing', () => {
  const empty: Overview = { services: [], gate: null, queues: [], comparison: null, teachers: [] }
  expect(steps(empty).map((s) => s.kind)).toEqual(['none', 'none', 'none', 'none'])
  expect(steps({ ...empty, gate })[3]).toMatchObject({ kind: 'bad', detail: '4 điều kiện chưa đạt' })
})

test('the newest set of pictures counts, not the first one', () => {
  const queue = (dataset: string, time: number) => ({ id: dataset, run: dataset, time, dataset, strategy: 'log', count: 1, content: {} })
  const data: Overview = { services: [], gate: null, comparison: null, teachers: [], queues: [queue('BDD100K', 1), queue('KITTI', 2)] }
  expect(steps(data)[0]).toMatchObject({ run: 'KITTI', detail: 'Bộ mới nhất lấy từ KITTI' })
})

test('a teacher is weak for the reason that the rule gives', () => {
  const teacher = { run: 't', time: 1, model: 'yolo11l', usable: false, limits: { min_precision: 0.8, min_covered: 0.8 },
    quality: { Car: { precision: 0.7, recall: 0.9, covered: 0.9 }, Pedestrian: { precision: 0.9, recall: 0.52, covered: 0.6646 } } }
  const detail = steps({ services: [], gate: null, comparison: null, queues: [], teachers: [teacher] })[1]!.detail
  expect(detail).toBe('yolo11l. Nhãn đúng: Xe hơi 70,0%, cần 80%. Vật có nhãn hoặc được che: Người đi bộ 66,5%, cần 80%')
})

test('an answer that is not JSON is an error, not an endless wait', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response('<html>')))
  window.location.hash = link('gate')
  render(<App />)
  expect((await screen.findByRole('alert')).textContent).toContain('không đọc được')
})

test('the gate screen shows the refusal and the gains', async () => {
  serve({ '/api/gates': [gate] })
  window.location.hash = link('gate')
  render(<App />)
  expect(await screen.findByRole('heading', { name: 'Từ chối, 4 điều kiện chưa đạt' })).toBeTruthy()
  expect(screen.getByText('+0,91 điểm')).toBeTruthy()
  expect(screen.getByRole('link', { name: 'Cổng duyệt' }).getAttribute('aria-current')).toBe('page')
})

test('the gate screen says how many persons were lost, next to what is usual', async () => {
  const seeds = { 42: { found_before: 500, found_after: 480, lost_at_least: 45, gained_at_least: 25 } }
  serve({ '/api/gates': [{ ...gate, persons: { seeds, same_training: { lost_share_mean: 0.118, lost_share_max: 0.16 }, min_confidence: 0.25 } }] })
  window.location.hash = link('gate')
  render(<App />)
  const row = (await screen.findByRole('heading', { name: 'Người bị bỏ sót thêm' })).closest('li')!
  expect(row.textContent).toContain('Seed 42: từ 45 (9,0%)')
  expect(row.textContent).toContain('mất 11,8%, nhiều nhất 16,0%')
  expect(screen.getByRole('heading', { name: 'Từ chối, 4 điều kiện chưa đạt' })).toBeTruthy() // it is no condition
})

test('without two like trainings the gate screen says that there is nothing to compare with', async () => {
  const seeds = { 42: { found_before: 0, found_after: 3, lost_at_least: 0, gained_at_least: 3 } }
  serve({ '/api/gates': [{ ...gate, persons: { seeds, same_training: null, min_confidence: 0.25 } }] })
  window.location.hash = link('gate')
  render(<App />)
  const row = (await screen.findByRole('heading', { name: 'Người bị bỏ sót thêm' })).closest('li')!
  expect(row.textContent).toContain('Seed 42: từ 0 (0,0%)')
  expect(row.textContent).toContain('không có mốc để so')
})

test('a gate run without a comparison of persons says nothing about them', async () => {
  serve({ '/api/gates': [{ ...gate, persons: null }] })
  window.location.hash = link('gate')
  render(<App />)
  await screen.findByText('+0,91 điểm')
  expect(screen.queryByRole('heading', { name: 'Người bị bỏ sót thêm' })).toBeNull()
})

test('a picked frame names its strongest signal', () => {
  expect([mainReason({ anomaly: 0.4, camera_lidar: 0.9 }), mainReason({ new_signal: 1 }), mainReason({}), mainReason(undefined)])
    .toEqual(['vật chỉ LiDAR thấy', 'new_signal', '', ''])
})

test('an error can be tried again', async () => {
  const answers: Record<string, unknown> = {}
  serve(answers)
  window.location.hash = link('gate')
  render(<App />)
  expect((await screen.findByRole('alert')).textContent).toBe('không có')
  answers['/api/gates'] = []
  await userEvent.click(screen.getByRole('button', { name: 'Thử lại' }))
  expect(await screen.findByText('Chưa có lần duyệt nào')).toBeTruthy()
})

test('stepping through frames keeps the address and the limits', async () => {
  const calls = serve({ ...sequence, '/api/frames/0001/5': frame(5), '/api/frames/0001/6': frame(6) })
  window.location.hash = link('frames', { sequence: '0001', frame: 5 })
  render(<App />)
  expect(await screen.findByText('Không có hộp 3D')).toBeTruthy()
  expect(screen.getByText('10,2 m')).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: 'Khung sau' }))
  await waitFor(() => expect(calls).toContain('/api/frames/0001/6'))
  await waitFor(() => expect(window.location.hash).toBe('#/frames?sequence=0001&frame=6'))
  await waitFor(() => expect(screen.getByRole('button', { name: 'Khung sau' })).toHaveProperty('disabled', true))
})

test('an object that is hidden for a while has two runs', () => {
  expect(runs([0, 1, 2, 5, 6])).toEqual([[0, 2], [5, 6]])
})

test('objects share a row when they are not there together', () => {
  const track = (id: string, from: number, to: number) => ({ track_id: id, class: 'Car', frames: Array.from({ length: to - from + 1 }, (_, i) => from + i), distance: [] })
  const rows = lanes([track('c', 9, 12), track('a', 0, 5), track('b', 3, 8), track('d', 6, 7)], 13)
  expect(rows.map((r) => r.map((x) => x.track_id))).toEqual([['a', 'c'], ['b'], ['d']]) // d starts right after a, so their bars would touch
})

test('the pictures fill the window without scrolling', () => {
  expect(fit(912, 504, 16 / 9, 180)).toEqual({ columns: 4, limit: 16, width: 216 })
  expect(fit(912, 504, 16 / 9, 340)).toEqual({ columns: 2, limit: 4, width: 442 })
  for (const [w, h] of [[870, 500], [1250, 640], [2170, 1300], [700, 90], [300, 2000]] as const)
    for (const ratio of [16 / 9, 1242 / 375])
      for (const least of [180, 340]) {
        const { columns, limit, width } = fit(w, h, ratio, least), rows = limit / columns
        expect([Number.isInteger(rows), limit >= 1, limit <= 60]).toEqual([true, true, true])
        expect(rows * (width / ratio + 6) - 6).toBeLessThanOrEqual(h)
        expect(columns * (width + 6) - 6).toBeLessThanOrEqual(w)
      }
})

test('a chosen object shows its numbers, and one that is elsewhere opens at its first frame', async () => {
  const calls = serve({ ...sequence, '/api/frames/0001/5': frame(5), '/api/frames/0001/2': frame(2) })
  window.location.hash = link('frames', { sequence: '0001', frame: 5 })
  render(<App />)
  await userEvent.click(await screen.findByRole('button', { name: 'Xe hơi 4, khung 0 đến 6' }))
  expect(screen.getByText('4,0 × 2,0 × 1,5 m')).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: 'Người đi xe đạp 12, khung 2 đến 3' }))
  await waitFor(() => expect(calls).toContain('/api/frames/0001/2'))
})

test('a click on the bar of a pinned object goes there and keeps it, whatever the pointer passes', async () => {
  const calls = serve({ ...sequence, '/api/frames/0001/5': frame(5), '/api/frames/0001/6': frame(6) })
  window.location.hash = link('frames', { sequence: '0001', frame: 5 })
  render(<App />)
  const name = await screen.findByRole('button', { name: 'Xe hơi 4, khung 0 đến 6' })
  await userEvent.click(name)
  const area = name.parentElement!.parentElement!
  area.getBoundingClientRect = () => ({ left: 0, width: 60 }) as DOMRect
  fireEvent.click(name, { clientX: 60, detail: 1 })
  await waitFor(() => expect(calls).toContain('/api/frames/0001/6'))
  await userEvent.hover(screen.getByRole('button', { name: 'Người đi xe đạp 12, khung 2 đến 3' }))
  expect(name.getAttribute('aria-current')).toBe('true')
  expect(screen.getByText('4,0 × 2,0 × 1,5 m')).toBeTruthy()
})

test('the space bar plays to the last frame and stops, also without the list of objects', async () => {
  const calls = serve({ '/api/datasets': sequence['/api/datasets'], '/api/frames/0001/4': frame(4), '/api/frames/0001/5': frame(5), '/api/frames/0001/6': frame(6) })
  window.location.hash = link('frames', { sequence: '0001', frame: 4 })
  render(<App />)
  await screen.findByText('10,2 m')
  await userEvent.keyboard(' ')
  expect(screen.getByRole('button', { name: 'Dừng' })).toBeTruthy()
  await waitFor(() => expect(calls).toContain('/api/frames/0001/6'))
  expect(window.location.hash).toBe('#/frames?sequence=0001&frame=4') // the address waits until it stops
  await waitFor(() => expect(screen.getByRole('button', { name: 'Phát' })).toBeTruthy())
  await waitFor(() => expect(window.location.hash).toBe('#/frames?sequence=0001&frame=6'))
  expect(calls).not.toContain('/api/frames/0001/7')
})

test('no set shows a score that did not pick it', async () => {
  const random = { ...queue, id: 'bdd100k/random-42', strategy: 'random-42' }
  serve({ '/api/queues': [random], '/api/queues/bdd100k/random-42?start=0&limit=24': { ...page, ...random } })
  window.location.hash = link('pictures')
  render(<App />)
  expect(await screen.findByRole('button', { name: 'Xem ảnh a' })).toBeTruthy()
  expect(screen.queryByText(/0,50/)).toBeNull()
})

test('an interval below zero is not said to contain zero', () => {
  expect(reason('95% interval of the gain [-2.00, -1.00] pp includes no gain')).toBe('Từ −2,00 đến −1,00, chưa chắc là có tăng')
})

test('the comparison names what the model missed and what it added', async () => {
  const f = frame(5)
  f.objects[0]!.found = true
  f.objects[1]!.found = false
  f.detections = [{ class: 'Car', confidence: 0.9, box: [1, 2, 30, 40], right: true }, { class: 'Car', confidence: 0.4, box: [50, 2, 70, 9], right: false },
    { class: 'Car', confidence: 0.3, box: [80, 2, 90, 9], right: null }]
  serve({ ...sequence, '/api/datasets': { ...sequence['/api/datasets'], model: true }, '/api/frames/0001/5?model=true': f })
  window.location.hash = link('frames', { sequence: '0001', frame: 5 })
  render(<App />)
  for (const text of ['1 đúng', '1 bỏ sót', '1 thừa', '1 không xét', 'Bỏ sót: Người đi bộ', 'Thừa: Xe hơi']) expect(await screen.findByText(text)).toBeTruthy()
})

const queue: Queue = { id: 'bdd100k/instability', run: 'r', time: 1, dataset: 'BDD100K', strategy: 'instability', count: 2, content: { night: 1 } }
const page: QueuePage = { ...queue, start: 0, matching: 2, facets: { timeofday: { night: 1, daytime: 1 } },
  items: ['a', 'b'].map((name) => ({ name, picture: `/${name}`, instability: 0.5, timeofday: 'night', size: [1280, 720], boxes: name === 'a' ? [{ class: 'Car', box: [0, 0, 9, 9] }] : [] })) }

test('a filter goes to the address and to the server', async () => {
  const calls = serve({ '/api/queues': [queue], '/api/queues/bdd100k/instability?start=0&limit=24': page, '/api/queues/bdd100k/instability?start=0&limit=24&timeofday=night': { ...page, matching: 1, items: [page.items[0]] } })
  window.location.hash = link('pictures')
  render(<App />)
  await userEvent.selectOptions(await screen.findByRole('combobox', { name: 'Thời điểm' }), 'Đêm (1)')
  expect(await screen.findByText('1 trong 2 ảnh')).toBeTruthy()
  expect(calls).toContain('/api/queues/bdd100k/instability?start=0&limit=24&timeofday=night')
  expect(window.location.hash).toContain('timeofday=night')
  await userEvent.click(screen.getByRole('button', { name: 'Bỏ lọc' }))
  expect(await screen.findByText('2 ảnh')).toBeTruthy()
})

test('a picture opens large and the next one follows', async () => {
  serve({ '/api/queues': [queue], '/api/queues/bdd100k/instability?start=0&limit=24': page })
  window.location.hash = link('pictures')
  render(<App />)
  await userEvent.click(await screen.findByRole('button', { name: 'Xem ảnh a, Lúng túng 0,50' }))
  expect(await screen.findByRole('dialog', { name: '1 xe hơi' })).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: 'Ảnh sau' }))
  expect(await screen.findByRole('dialog', { name: 'Không có vật thể' })).toBeTruthy()
})

test('the large view goes on to the next page and stops at the end of the set', async () => {
  const items = Array.from({ length: 25 }, (_, i) => ({ ...page.items[0]!, name: `p${i}`, picture: `/p${i}`, boxes: Array.from({ length: i + 1 }, () => ({ class: 'Car', box: [0, 0, 9, 9] })) }))
  const at = (start: number) => ({ ...page, count: 25, matching: 25, start, items: items.slice(start, start + 24) })
  serve({ '/api/queues': [{ ...queue, count: 25 }], '/api/queues/bdd100k/instability?start=0&limit=24': at(0), '/api/queues/bdd100k/instability?start=24&limit=24': at(24) })
  window.location.hash = link('pictures')
  render(<App />)
  await userEvent.click(await screen.findByRole('button', { name: /^Xem ảnh p23,/ }))
  await userEvent.click(await screen.findByRole('button', { name: 'Ảnh sau' }))
  expect(await screen.findByRole('dialog', { name: '25 xe hơi' })).toBeTruthy()
  expect(window.location.hash).toContain('picture=25')
  expect(screen.getByRole('button', { name: 'Ảnh sau' })).toHaveProperty('disabled', true)
  await userEvent.keyboard('{ArrowLeft}')
  expect(await screen.findByRole('dialog', { name: '24 xe hơi' })).toBeTruthy()
  await userEvent.keyboard('{Escape}')
  await waitFor(() => expect(document.activeElement?.getAttribute('data-picture')).toBe('23')) // where one left, not where one began
})

test('an open picture stays open and can be left when the window gets another size', async () => {
  const items = Array.from({ length: 40 }, (_, i) => ({ ...page.items[0]!, name: `p${i}`, picture: `/p${i}`, boxes: Array.from({ length: i + 1 }, () => ({ class: 'Car', box: [0, 0, 9, 9] })) }))
  vi.stubGlobal('fetch', vi.fn(async (path: string) => {
    if (path === '/api/queues') return Response.json([{ ...queue, count: 40 }])
    const q = new URL(path, 'http://x').searchParams, start = Number(q.get('start')), limit = Number(q.get('limit'))
    return Response.json({ ...page, count: 40, matching: 40, start, items: items.slice(start, start + limit) })
  }))
  const measure: (() => void)[] = []
  vi.stubGlobal('ResizeObserver', class { constructor(act: () => void) { measure.push(act) } observe() {} unobserve() {} disconnect() {} })
  const height = vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(504), width = vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(912)
  window.location.hash = link('pictures', { from: 20 }) // not the start of a page of 16
  render(<App />)
  await userEvent.click(await screen.findByRole('button', { name: /^Xem ảnh p17,/ }))
  expect(await screen.findByRole('dialog', { name: '18 xe hơi' })).toBeTruthy()
  height.mockReturnValue(1000)
  act(() => measure.forEach((m) => m()))
  await userEvent.keyboard('{ArrowRight}')
  expect(await screen.findByRole('dialog', { name: '19 xe hơi' })).toBeTruthy()
  height.mockRestore(); width.mockRestore()
})

test('an address behind the end shows the last page', async () => {
  serve({ '/api/queues': [queue], '/api/queues/bdd100k/instability?start=96&limit=24': { ...page, start: 96, items: [] }, '/api/queues/bdd100k/instability?start=0&limit=24': page })
  window.location.hash = link('pictures', { from: 99 })
  render(<App />)
  expect(await screen.findByRole('button', { name: /^Xem ảnh a,/ })).toBeTruthy()
})

test('the language changes at once and is remembered', async () => {
  serve({ '/api/gates': [gate] })
  window.location.hash = link('gate')
  render(<App />)
  await screen.findByRole('heading', { name: 'Từ chối, 4 điều kiện chưa đạt' })
  await userEvent.click(screen.getByRole('radio', { name: 'EN' }))
  expect(screen.getByRole('heading', { name: 'Rejected, 4 conditions not met' })).toBeTruthy()
  expect(screen.getByText('+0.91 points')).toBeTruthy()
  expect([document.documentElement.lang, localStorage.getItem('apcl-language')]).toEqual(['en', 'en'])
  expect(document.body.textContent).not.toMatch(/[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]/i)
})

test('both languages say the same number of things about the server errors, the classes and the strategies', () => {
  const keys = () => [t().errors, t().classes, t().strategies, t().pictures.times, t().pictures.weathers, t().pictures.about, t().data.sets, t().gate.reasons.sources].map((x) => Object.keys(x))
  const vietnamese = keys()
  setLanguage('en')
  expect(keys()).toEqual(vietnamese)
})

test('every result of the simulator test that refuses a model has its own words', () => {
  for (const language of ['vi', 'en'] as const) {
    setLanguage(language)
    const words = ['not_run', 'failed', 'not_run on the same recordings for every seed'].map((r) => reason(`CARLA scenario: ${r}`))
    expect(new Set(words).size).toBe(3)
    expect(words.join()).not.toContain('CARLA scenario')
  }
})
