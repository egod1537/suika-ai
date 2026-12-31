import { useEffect, useId, useRef, useState } from "react"
import type { ReactNode } from "react"
import { ArrowUpRight, ChevronLeft, ChevronRight, Inbox, X } from "lucide-react"
import { busy, bytes, date, duration, fmt, label, short, values } from "./api"
import type { Artifact, Job, Sample, State, Values } from "./api"

export function Panel({
  title,
  action,
  children,
  className = "",
}: {
  title?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={"panel " + className}>
      {(title || action) && (
        <header className="panel-head">
          <h2>{title}</h2>
          {action}
        </header>
      )}
      {children}
    </section>
  )
}
export function Empty({ children = "기록 없음" }: { children?: ReactNode }) {
  return (
    <div className="empty">
      <Inbox size={22} />
      <div>{children}</div>
    </div>
  )
}
export function Badge({ state }: { state: State }) {
  return (
    <span className={"badge " + state}>
      <i />
      {label[state]}
    </span>
  )
}
export function Modal({
  title,
  children,
  close,
  small = false,
}: {
  title: string
  children: ReactNode
  close: () => void
  small?: boolean
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const node = dialog.current!
    node.showModal()
    return () => node.close()
  }, [])
  return (
    <dialog
      className={small ? "small" : ""}
      ref={dialog}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
    >
      <header className="panel-head">
        <h2>{title}</h2>
        <button className="icon" onClick={close} aria-label="닫기">
          <X />
        </button>
      </header>
      <div className="dialog-body">{children}</div>
    </dialog>
  )
}
export function Pager({
  offset,
  next,
  set,
}: {
  offset: number
  next?: number | null
  set: (v: number) => void
}) {
  return (
    <div className="row pager">
      <button
        className="icon"
        aria-label="이전 페이지"
        disabled={!offset}
        onClick={() => set(Math.max(0, offset - 40))}
      >
        <ChevronLeft />
      </button>
      <span>{Math.floor(offset / 40) + 1}</span>
      <button
        className="icon"
        aria-label="다음 페이지"
        disabled={!next}
        onClick={() => next && set(next)}
      >
        <ChevronRight />
      </button>
    </div>
  )
}
export function Progress({ job: j }: { job: Job }) {
  const { done, total, unit } = j.progress
  const ratio = total ? Math.min(1, done / total) : 0
  const eta = values(j.latest).eta
  return (
    <div className="progress">
      <div className="row between">
        <span>
          {fmt(done)} / {fmt(total)} {unit}
        </span>
        <strong>{fmt(100 * ratio, 1)}%</strong>
      </div>
      <progress value={ratio} max={1} aria-label="작업 진행률" />
      <div className="row between muted">
        <span>{j.stage}</span>
        <span>{busy(j) ? "남은 시간 " + duration(eta) : duration(j.elapsed)}</span>
      </div>
    </div>
  )
}
const units: Record<string, string> = {
  elapsed: "s",
  eta: "s",
  swap: "B",
  ram_available: "B",
  ram_total: "B",
  disk: "B",
  swap_delta: "B",
  rss: "B",
  rss_tree: "B",
  max_rss: "B",
  current_allocated_memory: "B",
  driver_allocated_memory: "B",
  bytes: "B",
  disk_write: "B",
  disk_read: "B",
  own_rss: "B",
}
export function formatField(k: string, x: unknown) {
  if (x == null) return "—"
  if (units[k] === "B" || k.endsWith("_bytes")) return bytes(x)
  if (units[k] === "s" || k === "seconds") return duration(x)
  if (k.endsWith("_ms")) return fmt(x, 3) + " ms"
  if (typeof x === "object") return JSON.stringify(x)
  return fmt(x, 5)
}
export function Facts({ record, keys }: { record?: Values; keys?: string[] }) {
  const entries = keys ?? Object.keys(record ?? {})
  if (!entries.length) return <Empty />
  return (
    <dl className="facts">
      {entries.map((k) => (
        <div key={k}>
          <dt>{k.replaceAll("_", " ")}</dt>
          <dd>{formatField(k, record?.[k])}</dd>
        </div>
      ))}
    </dl>
  )
}
export function KPIs({ rows }: { rows: [string, ReactNode, ReactNode?][] }) {
  return (
    <div className="kpis">
      {rows.map(([k, v, s]) => (
        <div key={k}>
          <span>{k}</span>
          <strong>{v ?? "—"}</strong>
          {s && <small>{s}</small>}
        </div>
      ))}
    </div>
  )
}
export function ArtifactList({ items }: { items?: Artifact[] }) {
  return items?.length ? (
    <div className="artifactlist">
      {items.map((a) => (
        <div className="row between" key={a.id}>
          <div>
            <b>{a.kind}</b>
            <small title={a.hash}>
              SHA256 · {short(a.hash)}　{bytes(a.bytes)}
            </small>
          </div>
          {a.shared ? (
            <a target="_blank" rel="noreferrer" href={"/api/v1/artifacts/" + a.id}>
              {short(a.id)} <ArrowUpRight size={14} />
            </a>
          ) : (
            <code title={a.id}>{a.id}</code>
          )}
        </div>
      ))}
    </div>
  ) : (
    <Empty>등록된 산출물이 없습니다.</Empty>
  )
}
export function Table({ headers, children }: { headers: string[]; children: ReactNode }) {
  return (
    <div className="tablewrap">
      <table>
        <thead>
          <tr>
            {headers.map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  )
}
export function JobTable({
  jobs,
  open,
  compact = false,
}: {
  jobs: Job[]
  open: (id: string) => void
  compact?: boolean
}) {
  if (!jobs.length) return <Empty />
  return (
    <Table
      headers={
        compact
          ? ["작업", "상태", "소요 시간", "등록"]
          : ["작업", "상태", "단계", "진행", "CPU / MPS", "소요 시간", "등록"]
      }
    >
      {jobs.map((j) => (
        <tr key={j.job_id}>
          <td>
            <button className="link" onClick={() => open(j.job_id)}>
              {j.request.config_id}
            </button>
            <small>
              {short(j.job_id)} · {j.request.job_type}
            </small>
          </td>
          <td>
            <Badge state={j.state} />
            {j.reason_code && <small>{j.reason_code}</small>}
          </td>
          {!compact && (
            <>
              <td>{j.stage}</td>
              <td>
                {j.progress.done} / {j.progress.total}
                <small>{j.progress.unit}</small>
              </td>
              <td>
                {j.request.resources.cpu_workers} × {j.request.resources.cpu_threads_per_worker} /{" "}
                {j.request.resources.gpu_slots}
              </td>
            </>
          )}
          <td>
            {duration(
              j.elapsed ?? (busy(j) && j.start_time ? Date.now() / 1000 - j.start_time : null),
            )}
          </td>
          <td>{date(j.request.created_at_utc)}</td>
        </tr>
      ))}
    </Table>
  )
}
export function Spark({ data, color = "var(--mint)" }: { data: number[]; color?: string }) {
  const id = useId()
  if (data.length < 2)
    return <div className="spark muted">{data.length ? "추세 수집 중" : "측정 대기"}</div>
  const lo = Math.min(...data),
    hi = Math.max(...data),
    range = hi - lo || 1
  const points = data
    .map((v, i) =>
      [(i / (data.length - 1)) * 210, hi === lo ? 20 : 36 - (32 * (v - lo)) / range].join(","),
    )
    .join(" ")
  return (
    <svg aria-hidden className="spark" viewBox="0 0 210 40" preserveAspectRatio="none">
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop stopColor={color} stopOpacity=".22" />
          <stop offset="1" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon points={"0,40 " + points + " 210,40"} fill={"url(#" + id + ")"} />
      <polyline
        points={points}
        fill="none"
        stroke={color}
        strokeWidth="1.6"
        strokeLinejoin="round"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  )
}
const colors = ["var(--mint)", "var(--violet)", "var(--amber)", "var(--blue)"]
export function Chart({
  events,
  lines,
  title,
  axis,
  fixed,
}: {
  events?: Sample[]
  lines: string[]
  title: string
  axis?: string
  fixed?: [number, number]
}) {
  const [hover, set] = useState<number>()
  const samples = (events ?? []).filter((e) =>
    lines.some((k) => typeof e.metrics[k]?.value === "number"),
  )
  const data = lines.map((k) =>
    samples
      .map((e, i) => ({ i, v: e.metrics[k]?.value }))
      .filter((p): p is { i: number; v: number } => typeof p.v === "number"),
  )
  const all = data.flat().map((p) => p.v)
  const min = fixed?.[0] ?? Math.min(...all),
    max = fixed?.[1] ?? Math.max(...all)
  const span = max - min || Math.max(1, Math.abs(max) * 0.1)
  const bottom = min - (fixed ? 0 : span * 0.08),
    top = max + (fixed ? 0 : span * 0.08)
  const y = (v: number) => 135 - ((v - bottom) / (top - bottom)) * 130
  const x = (i: number) => (samples.length < 2 ? 230 : (460 * i) / (samples.length - 1))
  const index = hover == null ? samples.length - 1 : Math.min(hover, samples.length - 1)
  const pos = (i: number) =>
    axis ? fmt(samples[i]?.metrics[axis]?.value) : date(samples[i]?.timestamp_utc, true)
  return (
    <div className="chart">
      <h3>{title}</h3>
      {!all.length ? (
        <Empty>측정값 없음</Empty>
      ) : (
        <>
          <div className="legend">
            {lines.map(
              (k, i) =>
                data[i].length > 0 && (
                  <span key={k}>
                    <i style={{ background: colors[i % 4] }} />
                    {k.replaceAll("_", " ")} <b>{fmt(samples[index]?.metrics[k]?.value, 4)}</b>
                  </span>
                ),
            )}
          </div>
          <div className="plot">
            <div className="scale">
              {[max, (max + min) / 2, min].map((v, i) => (
                <span key={i}>{fmt(v, 3)}</span>
              ))}
            </div>
            <svg
              viewBox="0 0 460 140"
              preserveAspectRatio="none"
              role="img"
              aria-label={title}
              onPointerMove={(e) => {
                const r = e.currentTarget.getBoundingClientRect()
                set(
                  Math.min(
                    samples.length - 1,
                    Math.max(
                      0,
                      Math.round(((e.clientX - r.left) / r.width) * (samples.length - 1)),
                    ),
                  ),
                )
              }}
              onPointerLeave={() => set(undefined)}
            >
              {[5, 70, 135].map((n) => (
                <line key={n} x1={0} x2={460} y1={n} y2={n} className="gridline" />
              ))}
              {data.map((s, l) => (
                <polyline
                  key={l}
                  points={s.map((p) => x(p.i) + "," + y(p.v)).join(" ")}
                  fill="none"
                  stroke={colors[l % 4]}
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                  strokeLinejoin="round"
                />
              ))}
              <line x1={x(index)} x2={x(index)} y1={2} y2={140} className="guideline" />
              {data.map((s, l) => {
                const p = s.find((a) => a.i === index)
                return p && <circle key={l} cx={x(p.i)} cy={y(p.v)} r={4} fill={colors[l % 4]} />
              })}
            </svg>
          </div>
          <div className="row between axis">
            <span>{pos(0)}</span>
            <b>
              {axis ?? "시각"} · {pos(index)}
            </b>
            <span>{pos(samples.length - 1)}</span>
          </div>
        </>
      )}
    </div>
  )
}
