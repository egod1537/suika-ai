import { useState } from "react"
import {
  ArrowRight,
  ChevronRight,
  Cpu,
  Database,
  HardDrive,
  MemoryStick,
  MonitorCheck,
} from "lucide-react"
import type { Context, History, Job, Sample, Values } from "./api"
import { bytes, date, duration, fmt, series, short, useRead, values } from "./api"
import { Badge, Chart, Empty, Facts, JobTable, KPIs, Panel, Progress, Spark, Table } from "./ui"

const pressure: Record<string, string> = {
  normal: "정상",
  warning: "경고",
  critical: "위험",
  unknown: "확인 불가",
}
function Host({ ctx, hist }: { ctx: Context; hist?: Sample[] }) {
  const m = values(ctx.home.resources)
  const ram =
    typeof m.ram_available === "number" && typeof m.ram_total === "number"
      ? m.ram_total - m.ram_available
      : undefined
  const cards = [
    { name: "CPU 사용률", unit: "%", v: fmt(m.cpu, 1), k: "cpu", icon: Cpu, c: "var(--mint)" },
    {
      name: "메모리 사용량",
      unit: "",
      v: bytes(ram),
      k: "ram_available",
      icon: MemoryStick,
      c: "var(--blue)",
    },
    {
      name: "스왑 사용량",
      unit: "",
      v: bytes(m.swap),
      k: "swap",
      icon: Database,
      c: "var(--violet)",
    },
    {
      name: "남은 디스크",
      unit: "",
      v: bytes(m.disk),
      k: "disk",
      icon: HardDrive,
      c: "var(--amber)",
    },
  ]
  return (
    <div className="host">
      {cards.map(({ name, unit, v, k, icon: Icon, c }) => (
        <div className="stat" key={name}>
          <span>
            <Icon style={{ color: c }} />
            {name}
          </span>
          <strong>
            {v}
            <em>{unit}</em>
          </strong>
          <Spark
            data={series(hist, k).map((x) => (k === "ram_available" ? Number(m.ram_total) - x : x))}
            color={c}
          />
        </div>
      ))}
    </div>
  )
}
function Active({ job, ctx, tail }: { job: Job; ctx: Context; tail: Sample[] }) {
  const id = job.job_id
  const history = useRead<History>("runs/" + id + "/metrics?kind=metric&limit=160", 13000)
  const incoming = tail.filter((e) => e.job_id === id && e.kind === "progress").at(-1)
  const cur = incoming && incoming.event_id > (job.latest?.event_id ?? 0) ? incoming : job.latest
  const m = values(cur),
    events = history.data?.events
  const last = values(events?.at(-1))
  const r = job.request
  const secondary =
    r.job_type === "perception_train"
      ? ["검증 F1", fmt(last.f1, 5)]
      : ["평균 점수", fmt(m.score_mean ?? last.score_mean)]
  const what =
    m.nodes_s != null
      ? "노드/s"
      : m.physics_ticks_s != null
        ? "틱/s"
        : m.episodes_s != null
          ? "게임/s"
          : "샘플/s"
  return (
    <div className="activejob">
      <div className="row wrap">
        <button className="link strong" onClick={() => ctx.open(id)}>
          {r.config_id}
          <ChevronRight />
        </button>
        <Badge state={job.state} />
        <code className="push">{short(id)}</code>
      </div>
      <div className="meta">
        {r.profile_id}　·　시드 {r.seed}　·　{duration(m.elapsed)} 경과
      </div>
      <Progress job={{ ...job, latest: cur }} />
      <KPIs
        rows={[
          [
            what,
            fmt(m.nodes_s ?? m.physics_ticks_s ?? m.episodes_s ?? m.samples_s ?? m.windows_s, 1),
          ],
          [secondary[0], secondary[1]],
          ["RSS", bytes(m.rss_tree)],
          ["MPS 드라이버", bytes(m.driver_allocated_memory)],
        ]}
      />
      {(events?.length ?? 0) > 1 && (
        <Chart
          events={events}
          title={last.train_total != null ? "에포크별 손실" : "훈련 및 검증 점수"}
          lines={
            last.train_total != null ? ["train_total", "val_total"] : ["score_mean", "val_score"]
          }
          axis="epoch"
        />
      )}
    </div>
  )
}
function Slots({ ctx }: { ctx: Context }) {
  const cpu = ctx.home.active.reduce(
    (n, j) => n + j.request.resources.cpu_workers * j.request.resources.cpu_threads_per_worker,
    0,
  )
  const gpu = ctx.home.active.reduce((n, j) => n + j.request.resources.gpu_slots, 0)
  const p = String(values(ctx.home.resources).pressure ?? "unknown")
  return (
    <Panel
      title="자원 할당"
      action={
        <button className="link" onClick={() => ctx.go("safety")}>
          안전 점검 <ArrowRight />
        </button>
      }
    >
      <div className="stack inset">
        {[
          ["CPU 스레드", cpu, ctx.profiles.caps.cpu],
          ["MPS 슬롯", gpu, ctx.profiles.caps.gpu],
        ].map(([name, n, total]) => (
          <div key={name}>
            <div className="row between">
              <span>{name}</span>
              <b>
                {n} / {total}
              </b>
            </div>
            <div className="slots">
              {Array.from({ length: Number(total) }, (_, i) => (
                <i key={i} className={i < Number(n) ? "lit" : ""} />
              ))}
            </div>
          </div>
        ))}
        <div className="row between">
          <span>메모리 압력</span>
          <b className={p === "normal" ? "ok" : "off"}>{pressure[p]}</b>
        </div>
        <div className="row between">
          <span>가용 메모리</span>
          <b>{bytes(values(ctx.home.resources).ram_available)}</b>
        </div>
        <div className="row between">
          <span>GPU 사용률 · 온도</span>
          <span className="muted">측정 미지원</span>
        </div>
      </div>
    </Panel>
  )
}
export function Home({ ctx, tail }: { ctx: Context; tail: Sample[] }) {
  const { home: h } = ctx
  const history = useRead<History>("runs/host/metrics?limit=90&resolution=2", 9000)
  const last = useRead<Record<string, Job>>("highlights", 30000, ctx.revision)
  const m = values(h.resources)
  const val = last.data?.vision,
    policy = last.data?.policy,
    sim = last.data?.planning
  return (
    <>
      <div className="sectiontitle">
        <h2>Mac mini · M4</h2>
        <span>최근 3분</span>
      </div>
      <Host ctx={ctx} hist={history.data?.events} />
      <div className="layout">
        <div className="stack">
          <Panel
            title={
              <span>
                실행 중 <em>{h.active.length}</em>
              </span>
            }
            action={
              <button className="link" onClick={() => ctx.go("jobs")}>
                전체 작업 <ArrowRight />
              </button>
            }
          >
            {h.active.map((j) => (
              <Active key={j.job_id} job={j} ctx={ctx} tail={tail} />
            ))}
            {!h.active.length && (
              <div className="idle">
                <MonitorCheck />
                <div>
                  <b>실행 중인 작업이 없습니다.</b>
                  <small>
                    대기 {h.counts.queued ?? 0}개 · 누적 성공 {h.counts.succeeded ?? 0}개
                  </small>
                </div>
              </div>
            )}
          </Panel>
          <Panel title="최근 평가">
            <div className="highlights">
              {(
                [
                  ["객체 탐지 F1", val, "f1"],
                  ["탐색 평균 점수", sim, "score_mean"],
                  ["정책 평균 점수", policy, "score_mean"],
                ] as const
              ).map(([title, j, k]) => (
                <button key={title} disabled={!j} onClick={() => j && ctx.open(j.job_id)}>
                  <span>{title}</span>
                  <strong>{fmt(j?.result?.[k], k === "f1" ? 5 : 1)}</strong>
                  <small>
                    {j
                      ? j.request.config_id +
                        " · " +
                        fmt(j.result?.episodes ?? j.result?.frames) +
                        " " +
                        (k === "f1" ? "프레임" : "게임")
                      : "결과 대기"}
                  </small>
                </button>
              ))}
            </div>
          </Panel>
          <Panel
            title="최근 작업"
            action={
              <button className="link" onClick={() => ctx.go("jobs")}>
                모두 보기 <ArrowRight />
              </button>
            }
          >
            <JobTable jobs={h.recent.slice(0, 6)} open={ctx.open} compact />
          </Panel>
        </div>
        <div className="stack">
          <Slots ctx={ctx} />
          <Panel
            title={
              <span>
                대기열 <em>{h.counts.queued ?? 0}</em>
              </span>
            }
          >
            {h.queue.length ? (
              h.queue.map((j) => (
                <button className="listitem" key={j.job_id} onClick={() => ctx.open(j.job_id)}>
                  {j.request.config_id}
                  <ChevronRight />
                </button>
              ))
            ) : (
              <p className="hint">대기 중인 작업이 없습니다.</p>
            )}
          </Panel>
          <Panel title="최근 경고 및 중단">
            {h.warnings.length ? (
              h.warnings.slice(0, 5).map((e) => (
                <button
                  className="listitem"
                  key={e.event_id}
                  onClick={() => e.job_id && ctx.open(e.job_id)}
                >
                  <div>
                    <b>{fmt(values(e).reason ?? e.stage)}</b>
                    <small>
                      {short(e.job_id)} · {date(e.timestamp_utc)}
                    </small>
                  </div>
                  <ChevronRight />
                </button>
              ))
            ) : (
              <p className="hint">경고 없음</p>
            )}
          </Panel>
          <Panel title="수집 상태">
            <div className="inset stack">
              <div className="row between">
                <span>마지막 수집</span>
                <b>{date(h.resources?.timestamp_utc, true)}</b>
              </div>
              <div className="row between">
                <span>스왑 변화</span>
                <b>{bytes(m.swap_delta)}</b>
              </div>
              <div className="row between">
                <span>API p95</span>
                <b>{fmt(ctx.health.api_p95_ms)} ms</b>
              </div>
            </div>
          </Panel>
        </div>
      </div>
    </>
  )
}

type Audit = {
  seq: number
  at: string
  actor: string
  action: string
  job?: string
  old_state?: string
  new_state?: string
  reason?: string
  ok: number
}
export function Safety({ ctx }: { ctx: Context }) {
  const [before, page] = useState<number>()
  const audit = useRead<Audit[]>(
    "audit" + (before ? "?before=" + before : ""),
    before ? 0 : 20000,
    ctx.revision,
  )
  const history = useRead<History>("runs/host/metrics?limit=360&resolution=10", 15000)
  const v = values(ctx.home.resources),
    cap = ctx.profiles.caps
  const mem = ctx.home.active.map((j) => values(j.latest))
  const sum = (key: string) =>
    mem.length && mem.every((m) => typeof m[key] === "number")
      ? mem.reduce((n, m) => n + Number(m[key]), 0)
      : null
  const known: Values = {
    ...v,
    api_rss: bytes(ctx.health.rss),
    api_cpu_one_core: ctx.health.cpu_one_core,
    api_p95_ms: ctx.health.api_p95_ms,
    database: bytes(ctx.home.db_bytes),
    viewers: ctx.health.viewers,
  }
  const events = history.data?.events.map((e) => ({
    ...e,
    metrics: Object.fromEntries(
      Object.entries(e.metrics).map(([k, m]) => [
        k,
        {
          ...m,
          value: typeof m.value === "number" && m.unit === "bytes" ? m.value / 2 ** 30 : m.value,
        },
      ]),
    ),
  }))
  return (
    <>
      <Panel
        title="mac-safe-v1"
        action={
          <span className={ctx.health.stop_latched ? "off" : "ok"}>
            {ctx.health.stop_latched ? "안전 중단" : "감시 활성화"}
          </span>
        }
      >
        <KPIs
          rows={[
            ["메모리 압력", pressure[String(v.pressure ?? "unknown")]],
            ["프로세스 트리 RSS", bytes(sum("rss_tree")), "상한 " + bytes(cap.tree)],
            ["MPS 드라이버", bytes(sum("driver_allocated_memory")), "상한 " + bytes(cap.driver)],
            ["디스크 여유", bytes(v.disk), "최소 " + bytes(cap.disk_reserve)],
          ]}
        />
      </Panel>
      <div className="two">
        <Slots ctx={ctx} />
        <Panel title="안전 한도">
          <Facts
            record={{
              single_process_rss: bytes(cap.rss),
              mps_fraction: cap.mps_fraction,
              consecutive_warnings: cap.warning_samples,
              wall_time: duration(cap.wall_seconds),
              max_queue: cap.queue,
              swap_growth: "1 GiB",
            }}
          />
        </Panel>
      </div>
      <div className="two">
        <Panel>
          <Chart title="스왑 · GiB" lines={["swap", "swap_delta"]} events={events} />
        </Panel>
        <Panel>
          <Chart title="디스크 여유 · GiB" lines={["disk"]} events={events} />
        </Panel>
      </div>
      <Panel title="호스트 및 대시보드">
        <Facts record={known} />
        <p className="hint">GPU 사용률, 온도, I/O 대기율은 센서 정보가 없어 표시하지 않습니다.</p>
      </Panel>
      <Panel
        title="감사 이력"
        action={
          <div className="row">
            <button disabled={!before} onClick={() => page(undefined)}>
              최신
            </button>
            <button
              disabled={audit.data?.length !== 60}
              onClick={() => page(audit.data?.at(-1)?.seq)}
            >
              이전 기록
            </button>
          </div>
        }
      >
        {audit.data?.length ? (
          <Table headers={["시각", "주체", "명령", "작업", "이전 → 이후", "결과"]}>
            {audit.data.map((e) => (
              <tr key={e.seq}>
                <td>{date(e.at)}</td>
                <td>{e.actor}</td>
                <td>{e.action}</td>
                <td>
                  {e.job ? (
                    <button className="link" onClick={() => ctx.open(e.job!)}>
                      {short(e.job)}
                    </button>
                  ) : (
                    "—"
                  )}
                </td>
                <td>
                  {fmt(e.old_state)} → {fmt(e.new_state)}
                </td>
                <td>{e.reason ?? (e.ok ? "성공" : "거부")}</td>
              </tr>
            ))}
          </Table>
        ) : (
          <Empty>{audit.error ?? "기록 없음"}</Empty>
        )}
      </Panel>
    </>
  )
}
