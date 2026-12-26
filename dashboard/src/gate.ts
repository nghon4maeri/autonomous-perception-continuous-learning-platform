import type { Gate } from './api'
import { number, reason, signed } from './format'

export type Condition = { name: string; needed: string; kind: 'good' | 'bad' | 'none'; found: string[] }

const RULES: [string, string, RegExp][] = [
  ['So sánh cùng điều kiện', 'Ít nhất 2 cặp, cùng dữ liệu, cùng cài đặt', /differ|was trained|were validated|per-image results|^needs \d+ seeds/],
  ['Nguồn của nhãn', 'Người gán, hoặc model thầy đã qua kiểm tra', /^label_source/],
  ['Mức tăng từng seed', 'mAP50 tăng ít nhất 0,5 điểm', /mAP50 gain/],
  ['Khoảng tin cậy 95%', 'Nằm trọn phía trên 0', /interval/],
  ['Độ trễ', 'p99 trong ngân sách', /latency/],
  ['Mô phỏng CARLA', 'Chạy và đạt', /^CARLA/],
]

/** The gate decides in Python and stores the reasons of a refusal. Here they are only sorted under the condition they belong to. */
export function conditions(gate: Gate): Condition[] {
  const left = new Set(gate.reasons)
  const rows = RULES.map(([name, needed, pattern]): Condition => {
    const against = gate.reasons.filter((r) => left.has(r) && pattern.test(r))
    against.forEach((r) => left.delete(r))
    const measured = value(name, gate)
    if (against.length) return { name, needed, kind: 'bad', found: name === 'Mức tăng từng seed' && measured ? [measured] : against.map(reason) }
    return measured === null ? { name, needed, kind: 'none', found: ['Lần duyệt này không có số đo'] } : { name, needed, kind: 'good', found: [measured] }
  })
  return [...rows, ...[...left].map((r): Condition => ({ name: 'Điều kiện khác', needed: '', kind: 'bad', found: [r] }))]
}

/** What was measured for a condition, or null when this gate run has nothing about it. The gate always checks the source of the
 *  labels and CARLA, and it stores only refusals: no reason means passed. */
function value(name: string, gate: Gate): string | null {
  if (name === 'So sánh cùng điều kiện') return gate.pairs.length ? `${gate.pairs.length} cặp` : null
  if (name === 'Mức tăng từng seed') return gate.pairs.length ? gate.pairs.map((p) => `Seed ${p.seed}: ${signed(p.gain_pp)}`).join(', ') : null
  if (name === 'Khoảng tin cậy 95%') return gate.interval_pp && `Từ ${signed(gate.interval_pp.low)} đến ${signed(gate.interval_pp.high)}`
  if (name === 'Độ trễ') {
    const seeds = Object.entries(gate.latency?.seeds ?? {})
    if (!gate.latency || !seeds.length || seeds.some(([, s]) => !s)) return null
    return `${seeds.map(([seed, s]) => `Seed ${seed}: ${number(s!.p99_ms, 1)} ms`).join(', ')}, ngân sách ${number(gate.latency.budget_p99_ms)} ms`
  }
  return gate.decision === 'eligible' ? 'Đạt' : 'Không có lý do từ chối'
}
