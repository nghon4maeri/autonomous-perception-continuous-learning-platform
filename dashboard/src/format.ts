export const number = (v: number, digits = 0) => v.toLocaleString('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace('-', '−')
export const signed = (v: number, digits = 2) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${number(Math.abs(v), digits)}`
export const day = (ms: number) => new Date(ms).toLocaleString('vi-VN', { dateStyle: 'short', timeStyle: 'short' })
export const short = (id: string) => id.slice(0, 8)

const CLASSES: Record<string, [string, string]> = {
  Car: ['--car', 'Xe hơi'], Van: ['--car', 'Xe van'], Pedestrian: ['--pedestrian', 'Người đi bộ'], Person: ['--pedestrian', 'Người ngồi'],
  Person_sitting: ['--pedestrian', 'Người ngồi'], Cyclist: ['--cyclist', 'Người đi xe đạp'], Truck: ['--other', 'Xe tải'], Tram: ['--other', 'Tàu điện'],
}
export const colour = (name: string) => `var(${CLASSES[name]?.[0] ?? '--other'})`
export const label = (name: string) => CLASSES[name]?.[1] ?? name

export const STRATEGIES: Record<string, string> = {
  'random-42': 'Ngẫu nhiên, seed 42', 'random-43': 'Ngẫu nhiên, seed 43', 'random-44': 'Ngẫu nhiên, seed 44',
  instability: 'Model lúng túng', novelty_diversity: 'Mới và đa dạng', log: 'Ảnh khó từ log',
}
export const strategy = (name: string) => STRATEGIES[name] ?? name

const SOURCES: Record<string, string> = { dataset_gt: 'Nhãn có sẵn của bộ dữ liệu', fixture: 'Nhãn giả để chạy thử' }

/** The gate writes its reasons in English for the log; the screen explains them. An unknown reason is shown as it is. */
export function reason(text: string): string {
  const rules: [RegExp, (m: RegExpMatchArray) => string][] = [
    [/^label_source ([^:]+):/, (m) => `${SOURCES[m[1]!] ?? `Nguồn "${m[1]}"`}, chưa phải nhãn được chấp nhận`],
    [/^seed (\S+): mAP50 gain ([+-][\d.]+) pp, needs \+([\d.]+)/, (m) => `Seed ${m[1]}: mAP50 thay đổi ${signed(Number(m[2]))} điểm, cần ít nhất +${number(Number(m[3]), 1)}`],
    [/^95% interval of the gain \[([+-][\d.]+), ([+-][\d.]+)\]/, (m) => `Từ ${signed(Number(m[1]))} đến ${signed(Number(m[2]))}, vẫn chứa 0`],
    [/^CARLA scenario: not_run/, () => 'Chưa chạy bài thử trong trình mô phỏng'],
    [/^latency not measured/, () => 'Chưa đo độ trễ'],
    [/^seed (\S+): latency not measured/, (m) => `Seed ${m[1]}: chưa đo độ trễ`],
    [/^seed (\S+): p99 latency ([\d.]+) ms .* budget of ([\d.]+) ms/, (m) => `Seed ${m[1]}: độ trễ p99 ${number(Number(m[2]), 1)} ms, ngân sách ${number(Number(m[3]), 1)} ms`],
  ]
  for (const [pattern, say] of rules) {
    const m = text.match(pattern)
    if (m) return say(m)
  }
  return text
}
