import { locale, t } from './i18n'

export const number = (v: number, digits = 0) => v.toLocaleString(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace('-', '−')
export const signed = (v: number, digits = 2) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${number(Math.abs(v), digits)}`
export const percent = (v: number, digits = 1) => `${number(v * 100, digits)}%`
export const day = (ms: number) => new Date(ms).toLocaleString(locale(), { dateStyle: 'short', timeStyle: 'short' })

const COLOURS: Record<string, string> = { Car: '--car', Van: '--car', Pedestrian: '--pedestrian', Person: '--pedestrian', Person_sitting: '--pedestrian', Cyclist: '--cyclist' }
export const colour = (name: string) => `var(${COLOURS[name] ?? '--other'})`
export const label = (name: string) => t().classes[name] ?? name
/** The signal that alone would give a picked frame the highest score, in words. */
export function mainReason(signals: Record<string, number> | undefined): string {
  const [first] = Object.entries(signals ?? {}).sort((a, b) => b[1] - a[1])
  return first ? t().signals[first[0]] ?? first[0] : ''
}

export const strategy = (name: string) => t().strategies[name] ?? name

/** The gate writes its reasons in English for the log; the screen explains them. An unknown reason is shown as it is. */
export function reason(text: string): string {
  const say = t().gate.reasons
  const rules: [RegExp, (m: string[]) => string][] = [
    [/^label_source ([^:]+):/, ([, s = '']) => say.source(say.sources[s] ?? say.unknownSource(s))],
    [/^seed (\S+): mAP50 gain ([+-][\d.]+) pp, needs \+([\d.]+)/, ([, seed = '', v, need]) => say.gain(seed, signed(Number(v)), number(Number(need), 1))],
    [/^95% interval of the gain \[([+-][\d.]+), ([+-][\d.]+)\]/, ([, low, high]) => say.interval(signed(Number(low)), signed(Number(high)))],
    [/^CARLA scenario: not_run on the same/, () => say.carlaMixed],
    [/^CARLA scenario: not_run/, () => say.carla],
    [/^CARLA scenario: failed/, () => say.carlaFailed],
    [/^latency not measured/, () => say.latency],
    [/^seed (\S+): latency not measured/, ([, seed = '']) => say.seedLatency(seed)],
    [/^seed (\S+): p99 latency ([\d.]+) ms .* budget of ([\d.]+) ms/, ([, seed = '', ms, budget]) => say.slow(seed, number(Number(ms), 1), number(Number(budget), 1))],
  ]
  for (const [pattern, words] of rules) {
    const m = text.match(pattern)
    if (m) return words(m)
  }
  return text
}
