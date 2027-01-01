import { useState } from "react"
import type { Artifact, Job, Recipe, Sample, Values } from "./api"
import { artifactUrl, fmt, useRead, values } from "./api"
import { Chart, Empty, Facts, KPIs, Panel, Table } from "./ui"

type Mark = {
  x: number
  y: number
  r: number
  type: number
  vx?: number
  vy?: number
  confidence?: number
  theta?: number
  omega?: number
  ax?: number
  ay?: number
  alpha?: number
}
type Overlay = {
  gt: Mark[]
  predictions: Mark[]
  time: number
  frame: number
  episode: string
  size: [number, number]
  width: number
  height: number
}
type Matrix = Record<string, Record<string, number>>
type Evaluation = {
  metrics: { class_confusion: Matrix; errors: Record<string, Values>; group_recall: Values }[]
  settings: Values
  cnn: Values
  template: Values
  input_size: number[]
  split: string
  distortion: string
  motion?: {
    fields: Record<string, Record<string, Values>>
    coverage: Record<string, Values>
    common_windows: number
  }
  timing_ms?: Record<string, Values>
  episodes?: Values[]
  motion_settings?: Values
}
function Frame({
  labels: l,
  board,
  mode,
}: {
  labels: Overlay
  board: Artifact
  mode: "gt" | "predictions" | "rgb"
}) {
  const [w, h] = l.size,
    gt = mode === "gt"
  const marks = mode === "rgb" ? [] : l[mode]
  return (
    <figure>
      <figcaption>
        {mode === "rgb" ? "RGB" : gt ? "정답 · GT" : "모델 추정"}{" "}
        {mode !== "rgb" && " · " + marks.length + "개"}
      </figcaption>
      <svg viewBox={"0 0 " + w + " " + h} role="img" aria-label={mode + " ROI"}>
        <image width={w} height={h} href={artifactUrl(board)} />
        <defs>
          <marker
            id={"tip-" + mode}
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="4"
            markerHeight="4"
            orient="auto"
          >
            <path d="M0 0L10 5L0 10Z" fill="#ffdea3" />
          </marker>
        </defs>
        {marks.map((o, i) => {
          const x = o.x * w,
            y = (1 - o.y) * h,
            c = gt ? "#f5f6ff" : "#53ffda"
          return (
            <g key={i}>
              <title>
                {[
                  o.type,
                  "p " + fmt(o.confidence, 4),
                  "vx " + fmt(o.vx),
                  "vy " + fmt(o.vy),
                  "θ " + fmt(o.theta),
                  "ω " + fmt(o.omega),
                  "ax " + fmt(o.ax),
                  "ay " + fmt(o.ay),
                  "α " + fmt(o.alpha),
                ].join(" · ")}
              </title>
              <circle
                cx={x}
                cy={y}
                r={Math.max(0, w * o.r)}
                fill="none"
                stroke={c}
                strokeDasharray="3 2"
              />
              {o.theta != null && (
                <line
                  x1={x}
                  y1={y}
                  x2={x + w * o.r * Math.cos(o.theta)}
                  y2={y - w * o.r * Math.sin(o.theta)}
                  stroke={c}
                  strokeWidth={2}
                />
              )}
              <circle cx={x} cy={y} r={2.2} fill={c} stroke="#111c27" strokeWidth={1} />
              {o.vx != null && o.vy != null && Math.hypot(o.vx, o.vy) > 0.1 && (
                <line
                  x1={x}
                  y1={y}
                  x2={x + (o.vx * 0.1 * w) / l.width}
                  y2={y - (o.vy * 0.1 * h) / l.height}
                  stroke="#ffdea3"
                  strokeWidth={1.6}
                  markerEnd={"url(#tip-" + mode + ")"}
                />
              )}
              <text
                x={x > w * 0.82 ? x - 5 : x + 4}
                y={y - 4}
                textAnchor={x > w * 0.82 ? "end" : "start"}
                fontWeight={600}
                fontSize={10}
                stroke="#111c27"
                fill={c}
                strokeWidth={2.2}
                paintOrder="stroke"
              >
                {o.type}
                {!gt && o.confidence != null && "·" + fmt(o.confidence * 100, 0) + "%"}
              </text>
            </g>
          )
        })}
      </svg>
    </figure>
  )
}
function Inspector({ items }: { items: Artifact[] }) {
  const [sample, pick] = useState(0)
  const [mode, set] = useState("비교")
  const each = (kind: string) => items.filter((a) => a.kind === kind).reverse()
  const boards = each("board")
  const board = boards[sample]
  const a = each("labels")[sample]
  const { data: l, error } = useRead<Overlay>(a && "artifacts/" + a.id)
  if (!board) return null
  return (
    <Panel
      title="독립 환경 · 보드 ROI"
      action={
        <select
          value={sample}
          onChange={(e) => pick(Number(e.target.value))}
          aria-label="프레임 선택"
        >
          {boards.map((v, i) => (
            <option key={v.id} value={i}>
              {i < 4 ? "오차 상위 " + (i + 1) : "샘플 " + (i + 1)}
            </option>
          ))}
        </select>
      }
    >
      <div className="tabs">
        {["비교", "RGB", "정답", "모델 추정"].map((v) => (
          <button key={v} aria-pressed={mode === v} onClick={() => set(v)}>
            {v}
          </button>
        ))}
      </div>
      {l ? (
        <>
          <div className="frames">
            {(mode === "비교" || mode === "정답") && <Frame mode="gt" labels={l} board={board} />}
            {(mode === "비교" || mode === "모델 추정") && (
              <Frame mode="predictions" labels={l} board={board} />
            )}
            {mode === "RGB" && <Frame mode="rgb" labels={l} board={board} />}
          </div>
          <p className="hint center">
            {l.episode} · 프레임 {l.frame} · {fmt(l.time, 3)} s · 화살표는 현재 속도로 0.1초간
            이동한 거리
          </p>
        </>
      ) : (
        <Empty>{error ?? "불러오는 중"}</Empty>
      )}
    </Panel>
  )
}
function Confusion({ matrix: m }: { matrix: Matrix }) {
  const types = [
    ...new Set([...Object.keys(m), ...Object.values(m).flatMap((r) => Object.keys(r))]),
  ]
    .filter((k) => /^\d+$/.test(k))
    .sort((a, b) => Number(a) - Number(b))
  const cols = [...types, "miss"]
  return (
    <Panel title="유형 혼동 행렬">
      <p className="hint">
        행은 실제 유형, 열은 추정 유형입니다. 색 농도는 각 행에서 차지한 비율입니다.
      </p>
      <Table headers={["GT ↓", ...cols]}>
        {[...types, "extra"].map((k) => {
          const total = Object.values(m[k] ?? {}).reduce((s, n) => s + n, 0)
          return (
            <tr key={k}>
              <td>{k}</td>
              {cols.map((x) => {
                const n = m[k]?.[x] ?? 0
                return (
                  <td
                    key={x}
                    style={{
                      backgroundColor:
                        "color-mix(in srgb, var(--" +
                        (x === k ? "mint" : "red") +
                        ") " +
                        (total ? Math.sqrt(n / total) * 45 : 0) +
                        "%, transparent)",
                    }}
                    title={fmt(total ? (100 * n) / total : 0) + "%"}
                  >
                    {n || "·"}
                  </td>
                )
              })}
            </tr>
          )
        })}
      </Table>
    </Panel>
  )
}

function Motion({ report: r }: { report: Evaluation }) {
  const [method, choose] = useState("")
  if (!r.motion) return null
  const methods = Object.keys(r.motion.fields)
  const key = methods.includes(method) ? method : methods.includes("direct") ? "direct" : methods[0]
  const unit: Record<string, string> = {
    vx: "m/s",
    vy: "m/s",
    theta: "rad",
    omega: "rad/s",
    ax: "m/s²",
    ay: "m/s²",
    alpha: "rad/s²",
  }
  return (
    <>
      <Panel
        title="운동 상태 · 유효 표본"
        action={
          <select aria-label="추정 방식" value={key} onChange={(e) => choose(e.target.value)}>
            {methods.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        }
      >
        <p className="hint">
          {r.split} · {fmt(r.episodes?.length)}경기 · 8프레임 공통 {fmt(r.motion.common_windows)}
          구간 · 기준 오차는 같은 표본에 0을 예측한 값입니다. 각도는 원형 오차로 계산합니다.
        </p>
        <Table
          headers={[
            "필드",
            "유효 / 정답",
            "비율",
            "MAE",
            "정지 기준 MAE",
            "RMSE",
            "p50",
            "p95",
            "단위",
          ]}
        >
          {Object.entries(r.motion.fields[key] ?? {}).map(([k, v]) => (
            <tr key={k}>
              <td>{k}</td>
              <td>
                {fmt(v.n)} / {fmt(v.valid_gt)}
              </td>
              {["coverage", "mae", "zero_mae", "rmse", "p50", "p95"].map((field) => (
                <td key={field}>{fmt(v[field], 4)}</td>
              ))}
              <td>{unit[k]}</td>
            </tr>
          ))}
        </Table>
      </Panel>
      <div className="two">
        <Panel title="상황별 탐지">
          <Table headers={["분류", "검출", "전체", "재현율"]}>
            {Object.entries(r.motion.coverage).map(([k, v]) => (
              <tr key={k}>
                <td>{k}</td>
                <td>{fmt(v.matched)}</td>
                <td>{fmt(v.n)}</td>
                <td>{fmt(v.recall, 4)}</td>
              </tr>
            ))}
          </Table>
        </Panel>
        <Panel title="프레임 지연 · ms">
          <p className="hint">
            저장된 웹 화면 · {fmt(r.motion_settings?.inference_device)} · 배치 1 · 초기 준비 구간
            제외
          </p>
          <Table headers={["단계", "n", "p50", "p95", "p99"]}>
            {Object.entries(r.timing_ms ?? {}).map(([k, v]) => (
              <tr key={k}>
                <td>{k}</td>
                {["n", "p50", "p95", "p99"].map((field) => (
                  <td key={field}>{fmt(v[field], 3)}</td>
                ))}
              </tr>
            ))}
            <tr>
              <td>카메라 · 대기열</td>
              <td colSpan={4}>오프라인 입력 · 측정 불가</td>
            </tr>
          </Table>
        </Panel>
      </div>
    </>
  )
}

export function Vision({ j, recipe, events }: { j: Job; recipe?: Recipe; events: Sample[] }) {
  const [expanded, toggle] = useState(false)
  const art = j.artifacts ?? [],
    a = art.find((v) => v.kind === "vision-report")
  const { data: report, error } = useRead<Evaluation>(a && "artifacts/" + a.id)
  const m = report?.metrics[1]
  const latest = { ...values(events.at(-1)), ...j.result }
  const size = report?.input_size ?? recipe?.options.size
  const capture = j.request.job_type === "perception_capture"
  if (capture)
    return (
      <Panel title="데이터 수집 및 분할">
        <Facts record={j.result ?? values(j.latest)} />
      </Panel>
    )
  return (
    <>
      <Panel
        title="Perception CNN"
        action={<code>{Array.isArray(size) ? size.join(" × ") : "128 × 192"} · T = 4</code>}
      >
        <p className="hint">
          Residual backbone → Temporal → Dense heads + UI heads
          {report && " · " + report.split + " · " + report.distortion}
        </p>
        <KPIs
          rows={[
            ["객체 F1", fmt(latest.f1, 5)],
            ["정밀도", fmt(latest.precision, 5)],
            ["재현율", fmt(latest.recall, 5)],
            ["작은 객체 재현율", fmt(latest.small_recall, 5)],
          ]}
        />
      </Panel>
      {events.some((e) => e.metrics.train_total) && (
        <div className="two">
          {(
            [
              ["학습 및 검증 손실", ["train_total", "val_total"]],
              ["탐지 성능", ["precision", "recall", "f1", "small_recall"]],
              ["구성 손실", ["val_heatmap", "val_offset", "val_radius", "val_velocity"]],
              [
                "위치 및 속도 오차",
                ["center_distance_px_mae", "velocity_xy_m_s_mae", "tracking_velocity_xy_m_s_mae"],
              ],
            ] as [string, string[]][]
          ).map(([title, lines]) => (
            <Panel key={title}>
              <Chart {...{ title, lines, events }} axis="epoch" />
            </Panel>
          ))}
        </div>
      )}
      {error && <div className="notice warn">{error}</div>}
      {m && report && (
        <>
          <Inspector items={art} />
          {report.motion && <Motion report={report} />}
          <div className="two">
            <Panel
              title="위치 · 반지름 · 속도"
              action={
                <button className="link" onClick={() => toggle(!expanded)}>
                  {expanded ? "요약" : "세부 항목"}
                </button>
              }
            >
              <Table headers={["측정 항목", "MAE", "RMSE", "N"]}>
                {Object.entries(m.errors)
                  .filter(
                    ([k]) =>
                      expanded ||
                      [
                        "center_distance_px",
                        "radius_m",
                        "velocity_xy_m_s",
                        "cnn_velocity_xy_m_s",
                        "tracking_velocity_xy_m_s",
                        "drop_x_normalized",
                      ].includes(k),
                  )
                  .map(([k, r]) => (
                    <tr key={k}>
                      <td>{k}</td>
                      <td>{fmt(r.mae, 5)}</td>
                      <td>{fmt(r.rmse, 5)}</td>
                      <td>{fmt(r.n ?? r.count)}</td>
                    </tr>
                  ))}
              </Table>
            </Panel>
            <Panel title="패널 인식 정확도">
              <Table headers={["항목", "CNN", "템플릿"]}>
                {Object.keys(report.template).map((k) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>{fmt(report.cnn[k], 4)}</td>
                    <td>{fmt(report.template[k], 4)}</td>
                  </tr>
                ))}
              </Table>
            </Panel>
          </div>
          <Confusion matrix={m.class_confusion} />
          <Panel title="신뢰도 보정 및 그룹별 재현율">
            <Facts
              record={{
                ...m.group_recall,
                threshold: report.settings.threshold,
                calibrated: report.settings.calibrated,
                ece: latest.ece,
              }}
            />
          </Panel>
        </>
      )}
    </>
  )
}
