import { useCallback, useEffect, useRef, useState } from "react"
import type { components } from "./api.generated"

type Schema = components["schemas"]
export type Selection = Schema["Selection"]
export type Status = Schema["Status"]
export type State = Status["state"]
export type Metric = {
  value: number | boolean | string | null
  unit: string
  available: boolean
  reason?: string
}
export type Sample = Omit<Schema["Event"], "metrics"> & { metrics: Record<string, Metric> }
export type Values = Record<string, number | string | boolean | null | undefined>
export interface Artifact {
  id: string
  job: string
  hash: string
  kind: string
  shared?: number
  bytes: number
  seed?: number
  config_id?: string
}
export interface Resources {
  cpu_workers: number
  cpu_threads_per_worker: number
  gpu_slots: number
  estimated_rss_bytes: number
  estimated_disk_bytes: number
  estimated_driver_bytes: number
  queue_limit: number
}
export interface Recipe {
  config_id: string
  profile_id: string
  job_type: NonNullable<Selection["job_type"]>
  seed: number
  resumable: boolean
  limits: NonNullable<Selection["limits"]>
  resources: Resources
  options: Values
  inputs: Partial<Record<"dataset" | "checkpoint", string>>
}
export interface Job extends Status {
  request: Recipe & {
    created_at_utc: string
    git_commit: string
    dataset_hash?: string
    config_hash: string
    checkpoint_id?: string
    dataset_id?: string
    depends_on: string[]
  }
  resumable: boolean
  elapsed?: number
  result?: Values
  artifacts?: Artifact[]
  latest?: Sample
  transitions?: Sample[]
  preflight?: { at: number; reason?: string; sample: Values }
  guard?: Values
  attempts?: number
}
export type Health = {
  role: string
  auth: string
  csrf: string
  expires: number
  connected: boolean
  stop_latched: boolean
  viewers: number
  rss: number
  cpu_one_core: number
  api_p95_ms: number | null
}
export type Overview = {
  resources: Sample | null
  stale: boolean
  age_seconds: number | null
  counts: Partial<Record<State, number>>
  active: Job[]
  warnings: Sample[]
  queue: Job[]
  seq: number
  db_bytes: number
  recent: Job[]
}
export type Jobs = { items: Job[]; next_cursor: number | null }
export type Profiles = { configs: Recipe[]; caps: Record<string, number> }
export type Page =
  | "overview"
  | "studies"
  | "strategy"
  | "jobs"
  | "vision"
  | "planning"
  | "policy"
  | "bench"
  | "safety"
export type Group = "vision" | "planning" | "policy" | "bench"
export type Go = (page: Page, job?: string) => void
export type Context = {
  health: Health
  home: Overview
  profiles: Profiles
  refresh: () => void
  go: Go
  open: (id: string) => void
  revision: number
  create: () => void
}
export type History = {
  events: Sample[]
  rollups: {
    minute: number
    name: string
    n: number
    sum: number
    lo: number
    hi: number
    unit: string
  }[]
  bounded: boolean
}

const base = "/api/v1/"
export const artifactUrl = (a: Artifact) => base + "artifacts/" + a.id
export async function request<T>(route: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(base + route, {
    credentials: "same-origin",
    cache: "no-store",
    ...options,
  })
  if (res.status === 401) {
    window.dispatchEvent(new Event("session-ended"))
    throw Error("다시 로그인해 주세요.")
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw Error(
      [res.status, typeof body.detail === "string" ? body.detail : "요청 실패"].join(" · "),
    )
  }
  return res.json()
}
export function mutate<T>(route: string, csrf: string, key: string, body: object = {}) {
  return request<T>(route, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf, "Idempotency-Key": key },
    body: JSON.stringify({ ...body, idempotency_key: key }),
  })
}
export function useRead<T>(route: string | undefined, period = 0, revision = 0) {
  const [data, set] = useState<{ path: string; value: T } | undefined>()
  const [error, fail] = useState<string>()
  const [counter, reload] = useState(0)
  const refresh = useCallback(() => reload((n) => n + 1), [])
  useEffect(() => {
    fail(undefined)
    if (!route) return
    const path = route
    const controller = new AbortController()
    let timer = 0
    async function poll() {
      try {
        const value = await request<T>(path, { signal: controller.signal })
        if (!controller.signal.aborted) {
          set({ path, value })
          fail(undefined)
        }
      } catch (e) {
        if (!controller.signal.aborted) fail(String(e))
      } finally {
        if (period && !controller.signal.aborted)
          timer = window.setTimeout(poll, document.hidden ? Math.max(10000, period) : period)
      }
    }
    void poll()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [route, period, revision, counter])
  return { data: data?.path === route ? data?.value : undefined, error, refresh }
}

// Durable events are hints. On reconnect backfill small pages first, then
// reload canonical snapshots on transitions or if the retention window moved.
export function useStream(initial: number | undefined, refresh: () => void) {
  const [online, setOnline] = useState(false)
  const [tail, setTail] = useState<Sample[]>([])
  const cursor = useRef<number | undefined>(undefined)
  const active = initial !== undefined
  if (active && cursor.current === undefined) cursor.current = initial
  useEffect(() => {
    if (!active) return
    let ended = false,
      wait = 750,
      socket: WebSocket | undefined,
      timer = 0,
      watch = 0
    const controller = new AbortController()
    function accept(page: Sample[]) {
      if (ended) return
      const entries = page.filter((e) => e.event_id > (cursor.current ?? 0))
      if (!entries.length) return
      if (entries.some((e) => e.kind === "transition" || e.kind === "checkpoint")) refresh()
      cursor.current = entries[entries.length - 1].event_id
      setTail((old) => [...old, ...entries].slice(-96))
    }
    function reconnect() {
      if (ended) return
      setOnline(false)
      clearTimeout(watch)
      clearTimeout(timer)
      timer = window.setTimeout(connect, wait + Math.random() * 300)
      wait = Math.min(30000, wait * 2)
    }
    async function connect() {
      if (ended) return
      try {
        for (let i = 0; i < 5; i++) {
          const result = await request<{
            events: Sample[]
            has_more: boolean
            first_available: number | null
          }>("events?limit=120&after_seq=" + cursor.current, { signal: controller.signal })
          if (ended) return
          if (result.first_available != null && (cursor.current ?? 0) + 1 < result.first_available)
            refresh()
          accept(result.events)
          if (!result.has_more) break
        }
        const url = new URL("/ws/v1/events", location.href)
        url.protocol = location.protocol === "https:" ? "wss:" : "ws:"
        url.searchParams.set("after_seq", String(cursor.current))
        const ws = (socket = new WebSocket(url))
        const track = () => {
          clearTimeout(watch)
          watch = window.setTimeout(() => ws.close(), 14000)
        }
        ws.onmessage = (msg) => {
          if (ended) return
          wait = 750
          setOnline(true)
          track()
          accept(JSON.parse(msg.data).events)
        }
        ws.onopen = track
        ws.onclose = reconnect
        ws.onerror = () => ws.close()
      } catch {
        reconnect()
      }
    }
    void connect()
    return () => {
      ended = true
      controller.abort()
      clearTimeout(timer)
      clearTimeout(watch)
      socket?.close()
    }
  }, [active, refresh])
  return { online, tail }
}

export function values(e?: Sample | null): Values {
  return Object.fromEntries(Object.entries(e?.metrics ?? {}).map(([k, m]) => [k, m.value]))
}
export function series(events: Sample[] | undefined, name: string) {
  return (events ?? [])
    .map((e) => e.metrics[name]?.value)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v))
}
export const busy = (j?: Job) =>
  !!j && ["running", "queued", "preflight", "pausing", "stopping"].includes(j.state)
export const short = (id?: string | null) => id?.slice(0, 8) ?? "—"
export function fmt(x: unknown, digits = 2) {
  if (x == null || x === "") return "—"
  if (typeof x !== "number") return typeof x === "boolean" ? (x ? "예" : "아니요") : String(x)
  if (!Number.isFinite(x)) return "—"
  if (x !== 0 && Math.abs(x) < 0.001) return x.toExponential(2)
  return x.toLocaleString("en-US", { maximumFractionDigits: digits })
}
export function bytes(v: unknown) {
  if (typeof v !== "number") return "—"
  const n = Math.min(3, Math.floor(Math.log(Math.max(1, Math.abs(v))) / Math.log(1024)))
  return fmt(v / 1024 ** n, n === 3 ? 2 : 1) + " " + ["B", "KiB", "MiB", "GiB"][n]
}
export function duration(v: unknown) {
  if (typeof v !== "number" || v < 0 || !Number.isFinite(v)) return "—"
  if (v < 60) return fmt(v, 1) + "초"
  return [
    v >= 3600 ? Math.floor(v / 3600) + "시간" : null,
    Math.floor((v % 3600) / 60) + "분",
    v < 3600 ? Math.floor(v % 60) + "초" : null,
  ]
    .filter(Boolean)
    .join(" ")
}
export function date(v: string | number | null | undefined, timeOnly = false) {
  if (!v) return "—"
  const d = new Date(typeof v === "number" ? 1000 * v : v)
  return (
    (timeOnly ? "" : d.toLocaleDateString("sv-SE").slice(5) + " ") + d.toLocaleTimeString("en-GB")
  )
}
export const label: Record<State, string> = {
  queued: "대기",
  running: "실행 중",
  preflight: "사전 점검",
  paused: "일시정지",
  pausing: "저장 중",
  stopping: "중단 중",
  stopped: "중단",
  succeeded: "성공",
  failed: "실패",
  blocked: "차단",
}
export const titles: Record<Page, string> = {
  overview: "개요",
  jobs: "작업 관리",
  studies: "실험 비교",
  strategy: "공간 전략 · 장기 PPO",
  vision: "화면 인식",
  planning: "시뮬레이션",
  policy: "정책 학습",
  bench: "프로파일링",
  safety: "자원 및 안전",
}
