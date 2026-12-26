import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, test, vi } from 'vitest'
import App from './App'
import type { Frame, Gate, Overview } from './api'
import { conditions } from './gate'
import { number, reason, signed } from './format'
import { link, parse } from './route'
import { steps } from './screens/LoopScreen'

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
  const { screen: name, query } = parse(link('khung-hinh', { chuoi: '0001', khung: 5 }))
  expect([name, query.get('chuoi'), query.get('khung')]).toEqual(['khung-hinh', '0001', '5'])
})

test('every reason of the gate stands under its condition', () => {
  const kinds = Object.fromEntries(conditions(gate).map((c) => [c.name, c.kind]))
  expect(kinds).toEqual({ 'So sánh cùng điều kiện': 'good', 'Nguồn của nhãn': 'bad', 'Mức tăng từng seed': 'bad', 'Khoảng tin cậy 95%': 'bad', 'Độ trễ': 'good', 'Mô phỏng CARLA': 'bad' })
})

test('a missing measurement is never shown as passed', () => {
  const old = { ...gate, reasons: [], interval_pp: null, latency: { budget_p99_ms: 20, seeds: { 42: { run: 'l', p99_ms: 11 }, 43: null } } }
  const kinds = Object.fromEntries(conditions(old).map((c) => [c.name, c.kind]))
  expect([kinds['Khoảng tin cậy 95%'], kinds['Độ trễ']]).toEqual(['none', 'none'])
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
  window.location.hash = link('cong-duyet')
  render(<App />)
  expect((await screen.findByRole('alert')).textContent).toContain('không đọc được')
})

test('the gate screen shows the refusal and the gains', async () => {
  serve({ '/api/gates': [gate] })
  window.location.hash = link('cong-duyet')
  render(<App />)
  expect(await screen.findByRole('heading', { name: 'Từ chối, 4 điều kiện chưa đạt' })).toBeTruthy()
  expect(screen.getByText('+0,91 điểm')).toBeTruthy()
  expect(screen.getByRole('link', { name: 'Cổng duyệt' }).getAttribute('aria-current')).toBe('page')
})

test('an error can be tried again', async () => {
  const answers: Record<string, unknown> = {}
  serve(answers)
  window.location.hash = link('cong-duyet')
  render(<App />)
  expect((await screen.findByRole('alert')).textContent).toBe('không có')
  answers['/api/gates'] = []
  await userEvent.click(screen.getByRole('button', { name: 'Thử lại' }))
  expect(await screen.findByText('Chưa có lần duyệt nào')).toBeTruthy()
})

test('stepping through frames keeps the address and the limits', async () => {
  const calls = serve({ '/api/frames/0001/5': frame(5), '/api/frames/0001/6': frame(6), '/api/datasets': { datasets: [], sequences: [{ name: '0001', split: 'train' }] } })
  window.location.hash = link('khung-hinh', { chuoi: '0001', khung: 5 })
  render(<App />)
  expect(await screen.findByText('Không có hộp 3D')).toBeTruthy()
  expect(screen.getByText('10,2 m')).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: 'Khung sau' }))
  await waitFor(() => expect(calls).toContain('/api/frames/0001/6'))
  expect(window.location.hash).toBe('#/khung-hinh?chuoi=0001&khung=6')
  await waitFor(() => expect(screen.getByRole('button', { name: 'Khung sau' })).toHaveProperty('disabled', true))
})
