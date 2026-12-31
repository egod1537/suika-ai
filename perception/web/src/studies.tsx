import { useEffect, useRef, useState } from "react"
import { Button, HTMLTable, Tab, Tabs } from "@blueprintjs/core"
import { ArrowRight, FilterRemove, SortAsc, SortDesc } from "@blueprintjs/icons"
import type { Context, State, Values } from "./api"
import { bytes, date, duration, fmt, label, request } from "./api"
import { Badge, Empty, Panel } from "./ui"

type Metrics = Record<string, number | undefined>
type Config = {
  kind: string
  phase: string
  split: string
  cohort: string
  diff: Values
  model: string | null
  feature: string | null
  encoder: string | null
  action: string | null
  strategy: string | null
  auxiliary: string | null
  observation: string
  probe?: string | null
  reward: string | null
  budget: number | null
  target: number
  eval_seed: number
  search: string | null
  simulations: number | null
  within_world?: number | null
  initialization?: string | null
}
export type Trial = {
  id: string
  name: string
  seq: number
  seed: number
  state: State
  stage: string
  created: string
  reason: string | null
  parent: string | null
  source_name?: string
  source_seed?: number
  actor?: string
  git: string
  hash: string
  dependencies: string[]
  wall_cap: number
  workers: number
  elapsed?: number
  rss_tree?: number
  max_rss?: number
  driver_allocated_memory?: number
  done?: number
  total?: number
  train: Metrics
  evaluation: Metrics
  config?: Config
  verified: boolean
  decision?: string
}
type Delta = { items: Trial[]; cursor: number; more: boolean; truncated: boolean }
const ROW_LIMIT = 1000
const PAGE_SIZE = 80
function combine(rows: Trial[], items: Trial[]) {
  const list = new Map(rows.map((r) => [r.id, r]))
  for (const r of items) {
    if ((list.get(r.id)?.seq ?? -1) <= r.seq) list.set(r.id, r)
  }
  return [...list.values()].sort((a, b) => b.seq - a.seq)
}
export function useStudies(enabled: boolean, revision: number) {
  const cursor = useRef(0)
  const [state, set] = useState<{ rows: Trial[]; truncated: boolean; loaded: boolean }>({
    rows: [],
    truncated: false,
    loaded: false,
  })
  const [error, fail] = useState<string>()
  const [earlierError, setEarlierError] = useState<string>()
  const [fetching, busy] = useState(false)
  const current = useRef<AbortController | null>(null)
  const moreRows = async () => {
    const ctrl = current.current
    const last = state.rows.at(-1)
    if (!ctrl || ctrl.signal.aborted || fetching || !last || state.rows.length >= ROW_LIMIT) return
    busy(true)
    setEarlierError(undefined)
    try {
      const back = await request<Delta>("experiments?limit=100&before=" + last.seq, {
        signal: ctrl.signal,
      })
      if (!ctrl.signal.aborted)
        set((old) => {
          const all = combine(old.rows, back.items)
          return { rows: all.slice(0, ROW_LIMIT), truncated: back.truncated || all.length > ROW_LIMIT, loaded: true }
        })
    } catch (e) {
      if (!ctrl.signal.aborted) setEarlierError(String(e))
    } finally {
      if (!ctrl.signal.aborted) busy(false)
    }
  }
  useEffect(() => {
    if (!enabled) return
    const ctrl = new AbortController()
    current.current = ctrl
    busy(false)
    let timer = 0
    async function refresh() {
      let more = false
      try {
        const first = !cursor.current
        const page = await request<Delta>("experiments?limit=160&since=" + cursor.current, {
          signal: ctrl.signal,
        })
        if (ctrl.signal.aborted) return
        cursor.current = page.cursor
        more = page.more
        if (first || page.items.length > 0)
          set((old) => {
            const rows = combine(old.rows, page.items)
            return {
              rows: rows.slice(0, ROW_LIMIT),
              truncated: old.truncated || page.truncated || rows.length > ROW_LIMIT,
              loaded: true,
            }
          })
        fail(undefined)
      } catch (e) {
        if (!ctrl.signal.aborted) fail(String(e))
      } finally {
        if (!ctrl.signal.aborted)
          timer = window.setTimeout(refresh, more ? 500 : document.hidden ? 30000 : 8000)
      }
    }
    void refresh()
    return () => {
      ctrl.abort()
      clearTimeout(timer)
    }
  }, [enabled, revision])
  return { ...state, error, moreRows, fetching, earlierError }
}
type Props = { ctx: Context; studies: ReturnType<typeof useStudies> }
const val = (r: Trial) =>
  r.config?.split === "val" &&
  r.verified &&
  r.evaluation.complete_rate === 1 &&
  r.evaluation.illegal === 0 &&
  r.evaluation.median_score != null
const diagnostic = (kind?: string) => kind === "diagnostics" || kind === "web_diagnostics"
const display = (r: Trial) => {
  const name = (r.source_name ?? r.name).replace(/^nm-/, "").toUpperCase()
  if (!r.source_name) return name
  if (diagnostic(r.config?.kind)) return name + " · 복기"
  if (r.config?.kind === "actor") return name + " · " + r.name.replace(/^nm-/, "").toUpperCase()
  return name + " · 화면"
}
const screen = (r: Trial) =>
  ["response", "sensor", "decisions", "supplement", "rare", "motion", "capture"].includes(
    r.config?.kind ?? "",
  )
const probes: Record<string, string> = {
  motion: "회전·가속도 포함",
  standard: "기본 인식",
  guide: "조준선 보완",
  guide_late: "후반 인식·조준선 보완",
  standard_late: "후반 인식",
}
function groupTitle(c: Config) {
  return [
    c.phase,
    c.split,
    c.observation === "trace"
      ? "보드 복기"
      : c.observation === "rgb_replay"
        ? "웹 명령 복기"
        : c.observation,
    c.probe && probes[c.probe],
    c.initialization && "PPO 추가학습",
    c.budget && fmt(c.budget) + "회",
    c.target && fmt(c.target) + "판",
    "시드 " + fmt(c.eval_seed),
  ]
    .filter(Boolean)
    .join(" · ")
}
export function StudyOverview({ ctx, studies: { rows, error } }: Props) {
  const latest = rows.find((r) => r.actor && r.config?.kind === "ppo" && val(r))
  const same = rows.filter(
    (r) => r.config?.cohort === latest?.config?.cohort && val(r) && r.config?.kind === "ppo",
  )
  const high = same.sort((a, b) => b.evaluation.median_score! - a.evaluation.median_score!)[0]
  const current = rows.find((r) => r.state === "running")
  if (error)
    return (
      <div role="alert" className="notice warn">
        실험 목록 갱신 지연 · {error}
      </div>
    )
  if (!rows.length) return null
  return (
    <div className="summaryline">
      <div>
        <small>장치 · 실행 단계</small>
        <b>{current ? display(current) + " · " + current.stage : "Mac mini"}</b>
      </div>
      <div>
        <small>최근 정책 체크포인트</small>
        <button className="link" disabled={!latest} onClick={() => latest && ctx.open(latest.id)}>
          {latest?.actor ?? "—"}
        </button>
      </div>
      <div>
        <small>
          동일 조건 검증 중앙값 최고 · {latest?.config?.phase ?? "—"} / {fmt(latest?.evaluation.n)}
          판
        </small>
        <b>{high ? display(high) + " · " + fmt(high.evaluation.median_score, 1) + "점" : "—"}</b>
      </div>
      <Button
        size="small"
        variant="minimal"
        endIcon={<ArrowRight />}
        onClick={() => ctx.go("studies")}
      >
        실험 비교
      </Button>
    </div>
  )
}

const columns = {
  scores: [
    ["n", "판"],
    ["median_score", "중앙값"],
    ["mean_score", "평균"],
    ["score_q1", "Q1"],
    ["score_q3", "Q3"],
    ["mean_drops", "생존 드롭"],
    ["score_per_drop", "점/드롭"],
    ["top_rate", "수박 %"],
    ["success_rate", "첫 소거 %"],
    ["complete_rate", "완료 %"],
    ["p95_ms", "p95 ms"],
    ["t.samples_s", "학습 결정/s"],
    ["rss", "최근 RSS"],
    ["elapsed", "경과"],
  ],
  cycles: [
    ["n", "판"],
    ["success_rate", "첫 소거 %"],
    ["repeat_rate", "반복 %"],
    ["removals_per_1000", "소거/1k 드롭"],
    ["double_removals", "성공"],
    ["failed_cycles", "실패"],
    ["censored_cycles", "중도 종료"],
    ["max_streak", "최장 연속"],
    ["success_q1", "성공 Q1"],
    ["success_median", "Q2 드롭"],
    ["success_q3", "Q3"],
    ["failed_median", "실패 Q2"],
    ["height", "잔여 높이"],
    ["occupancy", "점유율"],
    ["clearance", "위험선 여유"],
    ["open_width", "열린 폭"],
    ["samples", "복기 결정"],
    ["first_tops", "수박 도달 판"],
    ["observed_removals", "소거 확인"],
    ["accessible_fraction", "가림 없는 짝 %"],
    ["mean_contacts", "접촉 후보/장면"],
    ["wedge_fraction", "끼임 장면 %"],
    ["risk_merges", "위험선 인근 합성 결정"],
    ["chain_steps", "다중 합성 결정"],
  ],
  ppo: [
    ["t.decisions", "결정"],
    ["t.total_ticks", "틱"],
    ["t.total_updates", "업데이트"],
    ["t.total_waits", "대기"],
    ["t.total_removals", "소거"],
    ["t.training_average", "훈련 평균"],
    ["t.raw_reward", "보상"],
    ["t.actor_loss", "정책 손실"],
    ["t.critic_loss", "가치 손실"],
    ["t.entropy", "엔트로피"],
    ["t.kl", "KL"],
    ["t.clip_fraction", "클립"],
    ["t.gae_mean", "GAE 평균"],
    ["t.gae_std", "GAE 표준편차"],
    ["t.explained_variance", "설명 분산"],
    ["t.td_abs", "TD 절댓값"],
    ["t.return_mae", "리턴 MAE"],
    ["t.grad_norm", "기울기"],
    ["t.samples_s", "결정/s"],
    ["rss", "최근 RSS"],
    ["elapsed", "경과"],
  ],
  auxiliary: [
    ["t.ppo_grad", "PPO 기울기"],
    ["t.aux_grad", "보조 기울기"],
    ["t.cycle_n", "소거 유효 수"],
    ["t.cycle_positives", "소거 양성"],
    ["t.cycle_brier", "소거 Brier"],
    ["t.cycle_auroc", "소거 AUROC"],
    ["t.cycle_average_precision", "소거 AP"],
    ["t.cycle_ece", "소거 ECE"],
    ["t.survival_n", "생존 유효 수"],
    ["t.survival_positives", "생존 양성"],
    ["t.survival_auroc", "생존 AUROC"],
    ["t.survival_average_precision", "생존 AP"],
    ["t.survival_brier", "생존 Brier"],
    ["t.survival_ece", "생존 ECE"],
    ["t.curriculum_level", "단계"],
    ["t.probability_empty", "다음 빈 보드 %"],
    ["t.probability_mid", "다음 중반 %"],
    ["t.probability_late", "다음 후반 %"],
    ["t.starts_empty", "빈 보드 시작"],
    ["t.starts_mid", "중반 시작"],
    ["t.starts_watermelon", "수박 시작"],
    ["t.starts_near", "소거 직전"],
    ["t.starts_post", "소거 직후"],
  ],
  timing: [
    ["decisions", "평가 결정"],
    ["drops", "드롭"],
    ["waits", "대기"],
    ["wait_3", "3틱"],
    ["wait_5", "5틱"],
    ["wait_13", "13틱"],
    ["wait_25", "25틱"],
    ["wait_50", "50틱"],
    ["t.wait_score", "훈련 대기 점수"],
    ["hold_median", "웹 대기 Q2 틱"],
    ["hold_p95", "웹 대기 p95 틱"],
    ["hold_exact", "16틱 일치"],
    ["hold_over", "16틱 초과"],
    ["extra_merges", "초과 중 합성"],
    ["extra_points", "초과 중 점수"],
    ["median_duration_ticks", "중앙 틱"],
    ["p50_ms", "p50 ms"],
    ["p95_ms", "p95 ms"],
    ["p99_ms", "p99 ms"],
    ["decisions_s", "결정/s"],
  ],
  camera: [
    ["windows", "관측"],
    ["eligible", "판독"],
    ["coverage", "판독 %"],
    ["current_accuracy", "현재 %"],
    ["next_accuracy", "다음 %"],
    ["identical", "행동 일치 %"],
    ["both_drop", "양쪽 투하"],
    ["delta_x", "평균 |Δx|"],
    ["within", "범위 내 %"],
    ["wait_flip", "대기 전환 %"],
    ["reference_waits", "정답 대기"],
    ["estimated_waits", "추정 대기"],
    ["total_variation", "분포 거리"],
    ["latency_ms_p95", "CNN p95 ms"],
    ["actor_ms_p95", "정책 p95 ms"],
    ["motion_identical", "운동 제외 시 일치 %"],
    ["motion_delta_x", "운동 제외 |Δx|"],
    ["f1", "F1 %"],
    ["small_recall", "소과일 재현 %"],
    ["late_f1", "후반 F1 %"],
    ["tier9_f1", "종류 9 F1 %"],
    ["tier10_f1", "수박 F1 %"],
    ["center_distance_px_mae", "중심 MAE px"],
    ["selected_epoch", "선정 에포크"],
  ],
  search: [
    ["n", "판"],
    ["median_score", "중앙값"],
    ["mean_score", "평균"],
    ["mean_drops", "생존 드롭"],
    ["success_rate", "첫 소거 %"],
    ["simulations", "탐색 횟수"],
    ["simulations_s", "탐색/s"],
    ["mean_depth", "깊이"],
    ["t.teacher_samples", "BC 샘플"],
    ["t.val_decisions", "BC 검증"],
    ["t.val_ce", "검증 CE"],
    ["t.top1", "Top 1"],
    ["t.top3", "Top 3"],
    ["p95_ms", "p95 ms"],
    ["elapsed", "경과"],
  ],
}
type View = keyof typeof columns
const tabs: Record<View, string> = {
  scores: "검증",
  cycles: "사이클 · 전략",
  ppo: "PPO",
  auxiliary: "보조 학습 · 시작 상태",
  timing: "드롭 · 대기",
  search: "MCTS · BC",
  camera: "화면 관측",
}
function value(r: Trial, key: string) {
  if (key === "rss") return r.rss_tree ?? r.max_rss
  if (key === "elapsed") return r.elapsed
  if (key === "seq") return r.seq
  if (key.startsWith("t.")) return r.train[key.slice(2)]
  return r.evaluation[key]
}
function show(r: Trial, key: string) {
  const v = value(r, key)
  if (v == null) return "—"
  if (key === "rss") return bytes(v)
  if (key === "elapsed") return duration(v)
  if (
    key.endsWith("_rate") ||
    key.endsWith("_fraction") ||
    key.startsWith("t.probability_") ||
    [
      "current_accuracy",
      "next_accuracy",
      "coverage",
      "identical",
      "within",
      "wait_flip",
      "motion_identical",
      "f1",
      "small_recall",
      "late_f1",
      "tier9_f1",
      "tier10_f1",
    ].includes(key)
  )
    return fmt(v * 100, 1)
  return fmt(v, Math.abs(v) < 1 ? 4 : 2)
}
function decision(r: Trial) {
  if (r.reason) return r.reason
  if (!r.verified) return label[r.state] + " · " + r.stage
  if (r.config?.split === "train") return "학습 기록 분석 · 선정 제외"
  if (r.config?.split === "teacher") return "교사 데이터 · 선정 제외"
  if (r.config?.split !== "val") return "동결 평가 · 선정 제외"
  if (r.evaluation.illegal || r.train.errors || (r.evaluation.complete_rate ?? 1) < 1)
    return "승격 보류 · 오류 또는 미완료"
  if (diagnostic(r.config.kind)) return "복기 · 동일 장면 분석"
  if (r.config.kind === "supplement")
    return r.evaluation.eligible_fit === 1 ? "후반 검출 기준 통과" : "후반 검출 기준 미달"
  if (r.config.kind === "rare" || r.config.kind === "capture") return "관측 수집"
  if (r.config.kind === "motion") return "운동 추정 검증"
  if (screen(r)) return "동일 장면 비교 · 경기 점수 제외"
  if (r.decision) return r.decision
  if (r.config.phase === "smoke") return "동작 확인용"
  if (r.config.kind === "ppo" && r.config.budget && r.train.decisions !== r.config.budget)
    return "승격 보류 · 결정 예산 미달"
  if (r.config.phase === "pilot") return "예비 검증 · 다중 시드 필요"
  if (r.config.kind === "ppo") return "훈련 시드별 결과 · 종합 판정 전"
  if (r.config.kind === "actor") return "검증 전용 · 단독 승격 불가"
  if (r.config.kind === "search") return "교사 후보 · 배포 제외"
  return "판정 기록 없음"
}

function CostPlot({
  rows,
  active,
  pick,
}: {
  rows: Trial[]
  active?: string
  pick: (id: string) => void
}) {
  const candidates = rows.filter(
    (r) =>
      val(r) &&
      r.evaluation.p95_ms != null &&
      r.evaluation.score_q1 != null &&
      r.evaluation.score_q3 != null,
  )
  if (candidates.length < 2) return null
  const ceiling = Math.max(...candidates.map((r) => r.evaluation.score_q3!), 1) * 1.06
  const floor = Math.min(...candidates.map((r) => r.evaluation.score_q1!)) * 0.94
  const xmax = Math.max(...candidates.map((r) => r.evaluation.p95_ms!), 0.001) * 1.05
  const x = (v: number) => 52 + (v * 558) / xmax
  const y = (v: number) => 146 - (125 * (v - floor)) / (ceiling - floor)
  return (
    <figure className="study-chart">
      <figcaption>
        검증 중앙값과 사분위 범위 · 가로축은 p95 추론 시간(ms) · 세로축은 점수
      </figcaption>
      <svg
        viewBox="0 0 638 178"
        role="img"
        aria-label="정책 비용과 점수 분포. 수치는 표에서 확인할 수 있습니다."
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const score = floor + (ceiling - floor) * t
          return (
            <g key={t}>
              <line x1={52} x2={610} y1={y(score)} y2={y(score)} stroke="var(--line)" />
              <text x={45} y={y(score) + 4} textAnchor="end">
                {fmt(score, 0)}
              </text>
              <text x={x(xmax * t)} y={168} textAnchor="middle">
                {fmt(xmax * t, 2)}
              </text>
            </g>
          )
        })}
        {candidates.map((r) => {
          const e = r.evaluation,
            cx = x(e.p95_ms!),
            cy = y(e.median_score!)
          const selected = r.id === active
          const color = selected ? "var(--amber)" : "var(--mint)"
          return (
            <g key={r.id} onClick={() => pick(r.id)} className="point">
              <title>
                {display(r) +
                  " · " +
                  fmt(r.seed) +
                  " · " +
                  fmt(e.median_score) +
                  "점 · " +
                  fmt(e.p95_ms, 3) +
                  " ms"}
              </title>
              <line
                x1={cx}
                x2={cx}
                y1={y(e.score_q1!)}
                y2={y(e.score_q3!)}
                stroke={color}
                strokeWidth={selected ? 2 : 1}
                opacity=".75"
              />
              <circle cx={cx} cy={cy} r={selected ? 5 : 3} fill={color} />
              {selected && (
                <text x={cx} y={cy - 10} textAnchor={cx > 500 ? "end" : "start"}>
                  {display(r)}
                </text>
              )}
            </g>
          )
        })}
      </svg>
    </figure>
  )
}

function Trace({ item: r, ctx }: { item: Trial; ctx: Context }) {
  const c = r.config
  const diff = Object.entries(c?.diff ?? {}).map(([k, v]) => k + " = " + fmt(v, 6))
  return (
    <div className="trial-detail">
      <div className="row wrap">
        <strong>
          {display(r)} · {fmt(r.source_seed ?? r.seed)}
        </strong>
        <Badge state={r.state} />
        <span>{decision(r)}</span>
        <Button
          onClick={() => ctx.open(r.id)}
          size="small"
          className="push"
          endIcon={<ArrowRight />}
        >
          작업 상세
        </Button>
      </div>
      <dl>
        <dt>실행</dt>
        <dd>
          {r.id} · {date(r.created)} · {r.git}
        </dd>
        <dt>입력</dt>
        <dd>{r.parent ?? "—"}</dd>
        <dt>설정 SHA</dt>
        <dd title={r.hash}>{r.hash.slice(0, 16)}</dd>
        <dt>정책</dt>
        <dd>{r.actor ?? "—"}</dd>
        <dt>평가</dt>
        <dd>{c ? groupTitle(c) : "—"}</dd>
        <dt>구성</dt>
        <dd>
          {c
            ? [c.encoder, c.model, c.feature, c.strategy, c.auxiliary, c.reward, c.action]
                .filter(Boolean)
                .join(" / ")
            : "—"}
        </dd>
        <dt>변경점</dt>
        <dd>{diff.join(" · ") || (c ? "기준 설정" : "—")}</dd>
        <dt>예산</dt>
        <dd>
          {fmt(r.train.decisions)} / {fmt(c?.budget)} 결정 · CPU {r.workers} · {duration(r.elapsed)}{" "}
          / {duration(r.wall_cap)}
        </dd>
        {c?.within_world != null && (
          <>
            <dt>거리 기준</dt>
            <dd>
              두 관측에서 모두 투하한 장면의 게임 좌표 차이가 {fmt(c.within_world, 3)} 이하인 비율
            </dd>
          </>
        )}
        {c?.search && (
          <>
            <dt>탐색</dt>
            <dd>
              {c.search} · {fmt(c.simulations)}회/결정
            </dd>
          </>
        )}
        {r.dependencies.length > 0 && (
          <>
            <dt>선행 작업</dt>
            <dd>{r.dependencies.join(", ")}</dd>
          </>
        )}
      </dl>
    </div>
  )
}

export function Studies({ ctx, studies }: Props) {
  const { rows, error, loaded, truncated, moreRows, fetching, earlierError } = studies
  const [pageIndex, setPageIndex] = useState(0)
  const [tab, change] = useState<View>("scores")
  const [cohort, filter] = useState("")
  const [status, state] = useState("")
  const [query, find] = useState("")
  const [sort, order] = useState({ key: "seq", dir: -1 })
  const [choice, pick] = useState("")
  const groups = new Map(
    rows.flatMap((r) => (r.config ? [[r.config.cohort, r.config] as const] : [])),
  )
  const chosen = groups.get(cohort)
  const sortable = chosen?.split === "val" && !diagnostic(chosen.kind)
  const matching = rows.filter(
    (r) =>
      (!cohort || r.config?.cohort === cohort) &&
      (!status || r.state === status) &&
      (tab !== "camera" || screen(r)) &&
      (tab !== "auxiliary" || (r.config?.kind === "ppo" &&
        (r.config.auxiliary !== "H0" || r.config.diff["model.curriculum"] != null ||
         r.name.includes("-a00-")))) &&
      (tab !== "search" ||
        r.config?.kind === "search" ||
        r.config?.kind === "teacher" ||
        r.config?.kind === "imitation" ||
        r.name.includes("-i01-") ||
        !!r.train.teacher_samples ||
        r.name.includes("-a00-")) &&
      [
        r.name,
        r.source_name,
        r.source_seed,
        r.id,
        r.seed,
        r.config?.model,
        r.config?.strategy,
        r.config?.encoder,
        r.actor,
      ]
        .join(" ")
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
  )
  const sortKey = sortable ? sort.key : "seq"
  const sorted = matching.sort((a, b) => {
    const x = value(a, sortKey),
      y = value(b, sortKey)
    if (x == null || y == null) return Number(x == null) - Number(y == null)
    return (x - y) * (sortable ? sort.dir : -1) || b.seq - a.seq
  })
  const lastPage = Math.max(0, Math.ceil(sorted.length / PAGE_SIZE) - 1)
  const page = Math.min(lastPage, pageIndex)
  const visible = sorted.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)
  const selected = matching.find((r) => r.id === choice) ?? visible[0]
  useEffect(() => setPageIndex(0), [tab, sort, cohort, query, status])
  const flip = (delta: number) => {
    pick("")
    setPageIndex(page + delta)
  }
  const reset = () => {
    filter("")
    state("")
    find("")
    order({ key: "seq", dir: -1 })
    pick("")
  }
  const setGroup = (id: string) => {
    filter(id)
    order({ key: "seq", dir: -1 })
    pick("")
  }
  const table = (
    <div className="study-scroll" tabIndex={0} aria-label="실험별 측정 표" role="region">
      <HTMLTable compact striped interactive={false} className="study-matrix">
        <thead>
          <tr>
            <th scope="col">구성 · 학습 시드</th>
            <th>상태</th>
            {columns[tab].map(([k, t]) => (
              <th
                key={k}
                scope="col"
                aria-sort={sortKey === k ? (sort.dir > 0 ? "ascending" : "descending") : "none"}
              >
                <button
                  className="link"
                  disabled={!sortable}
                  onClick={() => order({ key: k, dir: sortKey === k ? -sort.dir : -1 })}
                >
                  {t}
                  {sortKey === k && (sort.dir > 0 ? <SortAsc /> : <SortDesc />)}
                </button>
              </th>
            ))}
            <th>선정 근거 · 상태</th>
          </tr>
        </thead>
        <tbody>
          {visible.map((r) => (
            <tr key={r.id} data-selected={r.id === selected?.id}>
              <td>
                <button
                  title={r.id}
                  aria-pressed={r.id === selected?.id}
                  className="link"
                  onClick={() => pick(r.id)}
                >
                  {display(r)} · {fmt(r.source_seed ?? r.seed)}
                </button>
              </td>
              <td>
                <Badge state={r.state} />
              </td>
              {columns[tab].map(([key]) => (
                <td key={key}>{show(r, key)}</td>
              ))}
              <td>{decision(r)}</td>
            </tr>
          ))}
        </tbody>
      </HTMLTable>
    </div>
  )
  return (
    <Panel className="study-board">
      {error && (
        <div className="notice warn" role="alert">
          갱신 실패 · {error} <button onClick={ctx.refresh}>다시 시도</button>
        </div>
      )}
      <div className="toolbar study-toolbar">
        <select
          aria-label="동일 평가 조건"
          value={cohort}
          onChange={(e) => setGroup(e.target.value)}
        >
          <option value="">전체 조건 · 최근순</option>
          {[...groups].map(([id, c]) => (
            <option value={id} key={id}>
              {groupTitle(c)}
            </option>
          ))}
        </select>
        <select aria-label="작업 상태" value={status} onChange={(e) => state(e.target.value)}>
          <option value="">전체 상태</option>
          {Object.entries(label).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <input
          type="search"
          value={query}
          onChange={(e) => find(e.target.value)}
          placeholder="구성, 실행 ID, 시드"
          aria-label="실험 검색"
        />
        <Button size="small" variant="minimal" icon={<FilterRemove />} onClick={reset}>
          초기화
        </Button>
        {truncated && rows.length < ROW_LIMIT && (
          <Button size="small" disabled={fetching} onClick={moreRows}>
            {fetching ? "불러오는 중" : "이전 실험 불러오기"}
          </Button>
        )}
        <small className="push">
          {truncated ? "최근 " : ""}
          {rows.length}건 중 {matching.length}건
        </small>
      </div>
      {earlierError && <div role="alert" className="notice warn">이전 실험 조회 실패 · {earlierError}</div>}
      {lastPage > 0 && (
        <nav className="study-pages" aria-label="실험 목록 페이지">
          <Button size="small" variant="minimal" disabled={page === 0} onClick={() => flip(-1)}>이전 쪽</Button>
          <span>{page + 1} / {lastPage + 1}</span>
          <Button size="small" variant="minimal" disabled={page === lastPage} onClick={() => flip(1)}>다음 쪽</Button>
        </nav>
      )}
      <div className="study-help">
        {tab === "auxiliary"
          ? "보조 지표는 마지막으로 기록된 롤아웃의 유효 표본 기준입니다. 시작 횟수는 누적이고, 다음 시작 확률은 새 경기가 시작될 때 적용됩니다."
          : chosen?.kind === "web_diagnostics"
          ? "투하 가능 시점부터 다음 투하까지의 관측 지연입니다. 정책이 선택한 대기와 구분합니다."
          : chosen?.kind === "diagnostics"
            ? "복기한 결정별 기하 측정입니다. 가림 없는 짝은 두 물체의 중심을 잇는 선분에 다른 물체가 없는 경우입니다."
            : tab === "camera"
              ? "행동 비교는 동일 장면에 한정합니다. 거리 오차는 양쪽 모두 투하한 경우만 집계합니다. 후반 F1은 별도로 수집한 수박 등장 게임의 수치입니다."
              : !sortable
                ? chosen
                  ? "동결 데이터는 점수순으로 정렬하지 않습니다."
                  : "같은 검증 조건을 고르면 지표별 정렬과 비교가 가능합니다."
                : "측정값이 없는 항목은 — 로 표시합니다. 점수순은 승격 순위와 다릅니다."}
      </div>
      <Tabs
        id="study-tabs"
        animate={false}
        renderActiveTabPanelOnly
        selectedTabId={tab}
        onChange={(id) => {
          change(id as View)
          order({ key: "seq", dir: -1 })
          pick("")
        }}
      >
        {(Object.keys(tabs) as View[]).map((id) => (
          <Tab
            disabled={false}
            key={id}
            id={id}
            title={tabs[id]}
            panel={
              !loaded ? (
                <Empty>{error ? "연결 대기" : "실험 요약을 불러오는 중…"}</Empty>
              ) : !selected ? (
                <Empty>조건에 맞는 실험이 없습니다.</Empty>
              ) : (
                <>
                  <div className="trial-inspect">
                    <Trace item={selected} ctx={ctx} />
                    {sortable && tab === "scores" && (
                      <CostPlot rows={matching} active={selected?.id} pick={pick} />
                    )}
                  </div>
                  {table}
                </>
              )
            }
          />
        ))}
      </Tabs>
    </Panel>
  )
}
