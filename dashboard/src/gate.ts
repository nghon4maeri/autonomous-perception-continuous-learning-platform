import type { Gate } from './api'
import { number, reason, signed } from './format'
import { t } from './i18n'

export type ConditionId = keyof ReturnType<typeof t>['gate']['names']
export type Condition = { id: ConditionId; kind: 'good' | 'bad' | 'none'; found: string[] }

const RULES: [ConditionId, RegExp][] = [
  ['fair', /differ|was trained|were validated|per-image results|^needs \d+ seeds/],
  ['labels', /^label_source/],
  ['gain', /mAP50 gain/],
  ['interval', /interval/],
  ['latency', /latency/],
  ['carla', /^CARLA/],
]

/** The gate decides in Python and stores the reasons of a refusal. Here they are only sorted under the condition they belong to. */
export function conditions(gate: Gate): Condition[] {
  const left = new Set(gate.reasons)
  const rows = RULES.map(([id, pattern]): Condition => {
    const against = gate.reasons.filter((r) => left.has(r) && pattern.test(r))
    against.forEach((r) => left.delete(r))
    const measured = value(id, gate)
    if (against.length) return { id, kind: 'bad', found: id === 'gain' && measured ? [measured] : against.map(reason) }
    return measured === null ? { id, kind: 'none', found: [t().gate.noMeasure] } : { id, kind: 'good', found: [measured] }
  })
  return [...rows, ...[...left].map((r): Condition => ({ id: 'other', kind: 'bad', found: [reason(r)] }))]
}

/** What was measured for a condition, or null when this gate run has nothing about it. The gate always checks the source of the
 *  labels and CARLA, and it stores only refusals: no reason means passed. */
function value(id: ConditionId, gate: Gate): string | null {
  const say = t().gate
  if (id === 'fair') return gate.pairs.length ? say.pairs(gate.pairs.length) : null
  if (id === 'gain') return gate.pairs.length ? gate.pairs.map((p) => say.seed(p.seed, signed(p.gain_pp))).join(', ') : null
  if (id === 'interval') return gate.interval_pp && say.range(signed(gate.interval_pp.low), signed(gate.interval_pp.high))
  if (id === 'latency') {
    const seeds = Object.entries(gate.latency?.seeds ?? {})
    if (!gate.latency || !seeds.length || seeds.some(([, s]) => !s)) return null
    return say.budget(seeds.map(([seed, s]) => say.seed(seed, `${number(s!.p99_ms, 1)} ms`)).join(', '), number(gate.latency.budget_p99_ms))
  }
  return gate.decision === 'eligible' ? say.passed : say.noRefusal
}
