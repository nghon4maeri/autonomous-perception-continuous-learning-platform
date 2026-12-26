import { ToggleGroup } from '@animate-ui/react/primitives/radix-ui/toggle-group'
import { AlertCircle, Check, CheckCircle2, CircleDashed, Copy, RefreshCw, XCircle } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import type { State } from '../api'

export function Title({ children, note }: { children: ReactNode; note?: ReactNode }) {
  return (
    <header className="mb-6 max-w-3xl">
      <h1 className="text-[28px] leading-tight font-medium">{children}</h1>
      {note && <p className="mt-1 text-ink-2">{note}</p>}
    </header>
  )
}

export function Section({ title, note, children, aside }: { title: string; note?: ReactNode; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="mb-8" aria-label={title}>
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-base font-medium">{title}</h2>
        {aside}
      </div>
      {note && <p className="-mt-2 mb-3 max-w-3xl text-sm text-ink-2">{note}</p>}
      {children}
    </section>
  )
}

export const Panel = ({ children, className = '' }: { children: ReactNode; className?: string }) => (
  <div className={`rounded-xl border border-line bg-surface ${className}`}>{children}</div>
)

const MARKS = {
  good: [CheckCircle2, 'text-good'], bad: [XCircle, 'text-bad'], wait: [AlertCircle, 'text-wait'], none: [CircleDashed, 'text-ink-2'],
} as const

/** A state is always an icon and a word, never a colour alone. */
export function Mark({ kind, children }: { kind: keyof typeof MARKS; children: ReactNode }) {
  const [Icon, tone] = MARKS[kind]
  return (
    <span className="inline-flex items-center gap-1.5 ">
      <Icon size={16} strokeWidth={1.5} className={`shrink-0 ${tone}`} aria-hidden />
      {children}
    </span>
  )
}

export function Table({ head, rows, caption }: { head: ReactNode[]; rows: ReactNode[][]; caption: string }) {
  return (
    <Panel className="overflow-x-auto">
      <table className="w-full border-collapse text-left text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-line text-ink-2">
            {head.map((h, i) => <th key={i} scope="col" className="px-4 py-2 font-medium">{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line last:border-0">
              {r.map((c, j) => <td key={j} className="px-4 py-2 align-top">{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  )
}

/** What a screen shows until its data is there, or instead of it. */
export function Loaded<T>({ state, children }: { state: State<T>; children: (data: T) => ReactNode }) {
  if (state.data !== null) return <>{children(state.data)}</>
  if (state.error)
    return (
      <Panel className="flex flex-wrap items-center gap-4 p-4">
        <span role="alert"><Mark kind="bad">{state.error}</Mark></span>
        <button onClick={state.retry} className="inline-flex min-h-9 items-center gap-2 rounded-lg border border-line px-3 transition-colors hover:bg-sunken">
          <RefreshCw size={16} strokeWidth={1.5} aria-hidden /> Thử lại
        </button>
      </Panel>
    )
  return <div role="status" className="flex h-32 items-center justify-center rounded-xl border border-line text-sm text-ink-2">Đang đọc dữ liệu</div>
}

/** Every result names the MLflow run it comes from; a click copies the full number. */
export function RunId({ id }: { id: string }) {
  const [copied, setCopied] = useState(false)
  const copy = () => navigator.clipboard?.writeText(id).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500) }, () => undefined)
  const Icon = copied ? Check : Copy
  return (
    <button onClick={copy} title={id} aria-label={copied ? 'Đã chép mã lần chạy' : `Chép mã lần chạy ${id}`}
      className="-mx-1 inline-flex min-h-6 items-center gap-1.5 rounded px-1 font-mono text-[13px] text-ink-2 transition-colors hover:bg-sunken hover:text-ink">
      {id.slice(0, 8)}<Icon size={12} strokeWidth={1.5} aria-hidden />
    </button>
  )
}

/** One choice out of a few. The surface slides to the new choice; it jumps when the system asks for less motion. */
export function Choice<T extends string>({ value, options, onChange, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <ToggleGroup.Root type="single" value={value} onValueChange={(v) => v && onChange(v as T)} aria-label={label}
      className="inline-flex flex-wrap gap-0.5 rounded-lg border border-line bg-surface p-0.5">
      {options.map(([v, text]) => (
        <ToggleGroup.Item key={v} value={v} className="min-h-8 rounded-md px-3 text-sm text-ink-2 data-[state=on]:bg-sunken data-[state=on]:text-ink">{text}</ToggleGroup.Item>
      ))}
    </ToggleGroup.Root>
  )
}

export function Tick({ checked, onChange, children, disabled }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode; disabled?: boolean }) {
  return (
    <label className={`inline-flex min-h-9 items-center gap-2 text-sm ${disabled ? 'text-ink-2' : 'cursor-pointer'}`}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} className="size-4 accent-(--ink)" />
      {children}
    </label>
  )
}
