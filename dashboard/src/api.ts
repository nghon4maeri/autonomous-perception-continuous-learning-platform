import { useCallback, useEffect, useState } from 'react'

export type Box3D = { x: number; y: number; z: number; length: number; width: number; height: number; yaw: number; coordinate_frame: string }
export type Labelled = { track_id: string; class: string; box: number[]; box3d: Box3D | null; found?: boolean | null }
/** `right`: null when nobody can say, because the box lies on an area or a class that KITTI does not label */
export type Detected = { class: string; confidence: number; box: number[]; right: boolean | null }
export type Frame = {
  sequence: string; split: string; index: number; frame: string; count: number; width: number; height: number; focal: number | null
  objects: Labelled[]; detections: Detected[] | null
}
export type Track = { track_id: string; class: string; frames: number[]; distance: (number | null)[] }
export type Sequence = { sequence: string; split: string; count: number; tracks: Track[] }
export type Pair = { seed: string; baseline_run: string; baseline_map50: number; candidate_run: string; candidate_map50: number; gain_pp: number }
/** Both counts are the least it can be: one person lost and another found in the same picture do not show. */
export type Persons = {
  seeds: Record<string, { found_before: number; found_after: number; lost_at_least: number; gained_at_least: number }>
  same_training: { lost_share_mean: number; lost_share_max: number } | null; min_confidence: number
}
export type Gate = {
  run: string; time: number; decision: 'rejected' | 'eligible'; reasons: string[]; pairs: Pair[]; split: string
  interval_pp: { low: number; high: number; drives: number } | null
  /** null: the models were not judged on the same pictures. Missing in older gate runs. */
  persons?: Persons | null
  latency?: { budget_p99_ms: number; seeds: Record<string, { run: string; p99_ms: number } | null> }
}
export type Content = Record<string, number>
export type Queue = { id: string; run: string; time: number; dataset: string; strategy: string; count: number; content: Content }
export type Item = {
  name: string; picture: string; sequence?: string; index?: number; score?: number; signals?: Record<string, number>; instability?: number | null; novelty?: number | null
  weather?: string | null; timeofday?: string | null; size?: [number, number]; boxes?: { class: string; box: number[] }[] | null
}
export type QueuePage = Queue & { start: number; matching: number; facets: Record<string, Record<string, number>>; items: Item[] }
export type Verdict = { strategy: string; gains_pp: Record<string, number>; mean_pp: number; low_pp: number; high_pp: number; better: boolean; against: string[] }
export type Overview = {
  services: { name: string; port: number; up: boolean; page: string | null }[]
  gate: Gate | null; queues: Queue[]; comparison: { run: string; verdicts: Verdict[] } | null
  teachers: { run: string; time: number; model: string; usable: boolean; limits: { min_precision: number; min_covered: number }; quality: Record<string, { precision: number; recall: number; covered: number }> }[]
}
export type Split = { name: string; pictures: number; groups: number; hash: string | null; night?: number }
export type Dataset = { id: string; splits: Split[]; shared: number }
export type Datasets = { datasets: Dataset[]; sequences: { name: string; split: string; frames: number }[]; model: boolean }

export type State<T> = { data: T | null; error: string | null; loading: boolean; retry: () => void }

/** Throws an Error whose message is a key of `t().errors`, or a text of the server. */
export async function load<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, { signal })
  } catch (e) {
    if (signal?.aborted) throw e
    throw new Error('offline')
  }
  const body = await response.json().catch(() => undefined)
  signal?.throwIfAborted()
  if (!response.ok) throw new Error(body?.error ?? 'unavailable')
  if (body === undefined) throw new Error('unreadable')
  return body as T
}

/** Loads `path` and again when it changes. The last answer stays visible while the next one loads. */
export function useApi<T>(path: string | null): State<T> {
  const [state, setState] = useState<{ data: T | null; error: string | null; loading: boolean }>({ data: null, error: null, loading: true })
  const [round, setRound] = useState(0)
  useEffect(() => {
    if (!path) return
    const stop = new AbortController()
    setState((s) => ({ ...s, loading: true, error: null }))
    load<T>(path, stop.signal).then(
      (data) => { if (!stop.signal.aborted) setState({ data, error: null, loading: false }) },
      (e: Error) => { if (!stop.signal.aborted) setState({ data: null, error: e.message, loading: false }) },
    )
    return () => stop.abort()
  }, [path, round])
  return { ...state, retry: useCallback(() => setRound((r) => r + 1), []) }
}
