import { useState } from "react"
import { ArrowUpRight, ChartSpline, GitBranch, ScanEye, SlidersHorizontal } from "lucide-react"
import { bytes, duration, fmt, short, useRead } from "./api"
import type { Context } from "./api"
import { Badge, Empty, Panel, Table } from "./ui"
import { gates, nameOf, palette, scalar, stages } from "./strategyData"
import type { Listing, Run, Study } from "./strategyData"
import { Learning, Outcomes, Pick } from "./strategyPlots"
import { PairedOverlay, VisualOverlay } from "./strategyReplay"
import "./strategy.css"

const sensitivity: Record<string, string> = {
  clean: "GT",
  measured: "실측 교란",
  coordinates: "위치",
  missing: "누락",
  class: "분류",
  delay_1: "1회 지연",
  delay_2: "2회 지연",
}
function Diagnostics({ record: d }: { record: Study }) {
  const v = d.visual
  if (v)
    return (
      <>
        <Panel title="화면 추정 오차">
          <div className="st-strip">
            <span>
              대응 물체{" "}
              <b>
                {fmt(v.matched)} / {fmt(v.objects)}
              </b>
            </span>
            <span>
              관측 불가 <b>{fmt(v.unknown)}</b>
            </span>
            <span>
              누락 <b>{fmt(v.missed)}</b>
            </span>
            <span>
              추가 검출 <b>{fmt(v.extra)}</b>
            </span>
            <span>
              위치 오차 <b>{fmt(v.mean_position_error, 5)}</b>
            </span>
            <span>
              분류 오류율 <b>{v.class_error == null ? "—" : fmt(100 * v.class_error) + "%"}</b>
            </span>
            <span>
              E 평균 절대 오차 <b>{fmt(v.e_mae, 5)}</b>
            </span>
          </div>
        </Panel>
        {!!d.frames && <VisualOverlay key={d.job.id} study={d} />}
      </>
    )
  const modes = Object.keys(d.sensitivity)
  if (modes.length < 2) return null
  return (
    <Panel title="관측 교란별 성능">
      <Table
        headers={["관측", "경기", "평균", "중앙값", "P10", "제거", "오류", "불법 행동", "P95 (ms)"]}
      >
        {modes.map((k) => {
          const a = d.sensitivity[k]
          return (
            <tr key={k}>
              <td>{sensitivity[k]}</td>
              {["n", "mean", "median", "p10", "clears", "failures", "illegal", "p95"].map((f) => (
                <td key={f}>{fmt(a[f], 3)}</td>
              ))}
            </tr>
          )
        })}
      </Table>
    </Panel>
  )
}

function useStudy(job: Run | undefined, revision: number) {
  const live = job && ["running", "queued", "pausing", "preflight"].includes(job.state)
  return useRead<Study>(job ? "strategy/" + job.id : undefined, live ? 15000 : 0, revision)
}

function StateCard({ ctx, study }: { ctx: Context; study: Study }) {
  const j = study.job,
    p = study.points.at(-1),
    rem = study.remaining
  const t = p?.time ? Date.parse(p.time) : NaN
  return (
    <Panel
      className="st-state"
      title={
        <>
          <GitBranch size={16} /> {nameOf(j)}
        </>
      }
      action={
        <button className="st-link" onClick={() => ctx.open(j.id)}>
          작업 기록 <ArrowUpRight size={15} />
        </button>
      }
    >
      <div className="st-strip">
        <span>
          상태 <Badge state={j.state} />
        </span>
        <span>
          패널 <b>{stages[j.panel] ?? j.panel}</b>
        </span>
        <span>
          학습 단계 <b>{j.phase ? "P" + j.phase : "—"}</b>
        </span>
        <span>
          경과 / 한도{" "}
          <b>
            {duration(j.elapsed)} / {duration(j.wall_cap)}
          </b>
        </span>
        <span>
          리비전 <b>{j.git}</b>
        </span>
        {j.parent && (
          <span>
            입력 <b>{short(j.parent)}</b>
          </span>
        )}
        {j.training_job && (
          <button className="st-link" onClick={() => ctx.go("strategy", j.training_job)}>
            학습 보기
          </button>
        )}
        {study.predecessor && (
          <button className="st-link" onClick={() => ctx.go("strategy", study.predecessor)}>
            이전 단계
          </button>
        )}
      </div>
      {j.reason && <p className="st-note">기록된 사유 · {j.reason}</p>}
      {study.end_epoch && (
        <>
          <div className="st-strip">
            <span>
              에포크{" "}
              <b>
                {fmt(p?.epoch)} / {study.end_epoch}
              </b>
            </span>
            <span>
              판정 <b>{gates[p?.gate ?? ""] ?? "보류"}</b>
            </span>
            <span>
              마지막 저장{" "}
              <b>{isFinite(t) ? duration(Math.max(0, (Date.now() - t) / 1000)) + " 전" : "—"}</b>
            </span>
            <span>
              결정 수 <b>{fmt(p?.added_decisions)}</b>
            </span>
            <span>
              RSS <b>{bytes(p?.rss_bytes ?? j.max_rss)}</b>
            </span>
            <span>
              LR <b>{fmt(p?.lr, 7)}</b>
            </span>
            <span>
              γ <b>{fmt(study.gamma, 4)}</b>
            </span>
          </div>
          <p className="st-note">
            {study.variant?.toUpperCase()} · λs {fmt(study.potential_scale)} · {j.init}
            {study.optimizer_reset != null &&
              " · 옵티마이저 " + (study.optimizer_reset ? "초기화" : "유지")}
            {study.critic_reset != null &&
              " · 가치망 " + (study.critic_reset ? "재설정" : "기본 상태 유지")}
            {study.rng && " · RNG " + study.rng}
            {study.schedule && " · LR " + study.schedule}
          </p>
          {rem && (
            <p className="st-note">
              작업 시작 시 남은 예산　GPU {duration(rem.gpu_seconds)} · 총 실행{" "}
              {duration(rem.wall_seconds)} · 디스크 {bytes(rem.disk_bytes)}
            </p>
          )}
          <p className="st-note">
            최근 5개 평가의 점수 추세가 10만 결정당 ±2% 구간에 들어오면 정체를 검토합니다. 이후
            중앙값 20% 상승 또는 첫 제거율 15%p 상승이 3회 지속되면 독립 패널로 확인합니다.
          </p>
        </>
      )}
    </Panel>
  )
}

function Inspector({ ctx, jobs }: { ctx: Context; jobs: Run[] }) {
  const first = useStudy(jobs[0], ctx.revision)
  const a = useStudy(jobs[1], ctx.revision),
    b = useStudy(jobs[2], ctx.revision),
    c = useStudy(jobs[3], ctx.revision)
  const err = first.error ?? a.error ?? b.error ?? c.error
  if (!first.data) return <Empty>{err ?? "실험 기록을 불러오는 중…"}</Empty>
  const focus = first.data
  const all = [focus, ...[a, b, c].flatMap((s) => (s.data ? [s.data] : []))]
  const train = all.filter((d) => d.points.length)
  const last = focus.points.at(-1)
  return (
    <>
      {err && <div className="notice warn">일부 비교 자료를 읽을 수 없습니다. {err}</div>}
      <StateCard ctx={ctx} study={focus} />
      {!!last && (
        <>
          <div className="st-figures">
            {[
              ["평균 점수", "mean"],
              ["중앙값", "median"],
              ["하위 10%", "p10"],
              ["제거 / 1,000회", "clear_per_1000"],
              ["추론 P95 · ms", "latency_p95_ms"],
            ].map(([title, k]) => (
              <div key={k}>
                <span>{title}</span>
                <strong>{fmt(scalar(last, k), 3)}</strong>
              </div>
            ))}
          </div>
          <Learning selection={train} />
        </>
      )}
      <Diagnostics record={focus} />
      <Outcomes studies={all} />
      {focus.replay && <PairedOverlay key={focus.job.id} studies={all} />}
    </>
  )
}

export function Strategy({ ctx, selected }: { ctx: Context; selected?: string }) {
  const [filter, setFilter] = useState("all"),
    [filterText, search] = useState(""),
    [pins, setPins] = useState<string[]>([])
  const [pages, setPages] = useState<number[]>([])
  const { data, error } = useRead<Listing>(
    "strategy" + (pages.length ? "?before=" + pages.at(-1) : ""),
    15000,
    ctx.revision,
  )
  if (!data) return <Empty>{error ?? "전략 실험을 불러오는 중…"}</Empty>
  const { items, budget } = data
  const rows = items.filter(
    (j) =>
      (filter === "all" || j.panel === filter) &&
      [j.id, j.config, j.arm, j.seed, j.state]
        .join(" ")
        .toLowerCase()
        .includes(filterText.trim().toLowerCase()),
  )
  const first =
    rows.find((r) => r.id === selected) ??
    rows.find((r) => r.panel === "val" && r.state === "running") ??
    rows.find((r) => r.state === "succeeded") ??
    rows[0]
  const compare = first
    ? [first, ...pins.flatMap((id) => items.filter((j) => j.id === id && id !== first.id))].slice(
        0,
        4,
      )
    : []
  const select = (j: Run) => {
    setPins((old) => old.filter((k) => k !== j.id))
    ctx.go("strategy", j.id)
  }
  const toggle = (id: string) =>
    setPins((old) =>
      old.includes(id)
        ? old.filter((k) => k !== id)
        : [...old.filter((k) => k !== first?.id).slice(-2), id],
    )
  const goto = (c: number[]) => {
    setPages(c)
    setPins([])
    ctx.go("strategy")
  }
  const groups = [...new Set(items.map((r) => r.panel).filter(Boolean))]
  return (
    <div className="st-view">
      {error && <p className="notice warn">{error}</p>}
      <div className="st-bar st-context">
        <span>
          <ChartSpline size={16} /> 시드별 원점수와 제거 기록
        </span>
        <span>
          GPU {budget.max_total_gpu_hours}시간 · 전체 {budget.max_total_wall_hours}시간 ·{" "}
          {budget.max_disk_gb} GB · P{budget.minimum_stage}–P{budget.maximum_stage}
        </span>
      </div>
      <Panel
        title={
          <>
            <SlidersHorizontal size={16} /> 실험 목록 <small>{rows.length}</small>
          </>
        }
        action={
          <div className="st-controls">
            <Pick
              label="평가 패널"
              current={filter}
              onPick={setFilter}
              options={{
                all: "전체 패널",
                ...Object.fromEntries(groups.map((k) => [k, stages[k] ?? k])),
              }}
            />
            <input
              placeholder="실험명 또는 시드"
              aria-label="실험 검색"
              value={filterText}
              onChange={(e) => search(e.target.value)}
            />
          </div>
        }
      >
        {!rows.length ? (
          <Empty>조건에 맞는 작업이 없습니다.</Empty>
        ) : (
          <div className="st-results">
            <Table
              headers={[
                "비교",
                "실험",
                "패널",
                "시드",
                "평균",
                "중앙값",
                "제거",
                "P95 (ms)",
                "상태",
                "경과",
                "사유",
              ]}
            >
              {rows.map((j) => {
                const position = compare.findIndex((q) => q.id === j.id)
                return (
                  <tr key={j.id} className={position === 0 ? "st-primary" : ""}>
                    <td>
                      <input
                        type="checkbox"
                        aria-label={nameOf(j) + " 비교"}
                        checked={position >= 0}
                        disabled={position === 0}
                        style={{ accentColor: palette[position] }}
                        onChange={() => toggle(j.id)}
                      />
                    </td>
                    <td>
                      <button
                        className="st-link"
                        style={{ color: palette[position] }}
                        title={j.id}
                        onClick={() => select(j)}
                      >
                        {j.config.replace(/^nm-/, "")}
                      </button>
                    </td>
                    <td>{stages[j.panel] ?? j.panel ?? "—"}</td>
                    <td>{j.seed}</td>
                    <td>{fmt(j.mean)}</td>
                    <td>{fmt(j.median)}</td>
                    <td>{fmt(j.clears)}</td>
                    <td>{fmt(j.p95, 3)}</td>
                    <td>
                      <Badge state={j.state} />
                    </td>
                    <td>{duration(j.elapsed)}</td>
                    <td>{j.reason ?? "—"}</td>
                  </tr>
                )
              })}
            </Table>
          </div>
        )}
        <div className="st-bar st-footer">
          <span>
            <ScanEye size={15} /> 실험명을 선택하고 최대 3개 작업을 추가로 비교할 수 있습니다.
          </span>
          <div className="st-controls">
            {pins.length > 0 && <button onClick={() => setPins([])}>비교 초기화</button>}
            {!!pages.length && <button onClick={() => goto(pages.slice(0, -1))}>이전</button>}
            {data.next_cursor != null && (
              <button onClick={() => goto([...pages, data.next_cursor!])}>다음</button>
            )}
          </div>
        </div>
      </Panel>
      {first && <Inspector jobs={compare} ctx={ctx} />}
    </div>
  )
}
