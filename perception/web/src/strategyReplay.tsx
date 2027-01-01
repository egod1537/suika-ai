import { useEffect, useState } from "react"
import { fmt, useRead } from "./api"
import { Panel, Empty } from "./ui"
import type { Game, Measurements, Study } from "./strategyData"
import { component, nameOf } from "./strategyData"
import { Pick, Plot } from "./strategyPlots"

type ObjectRow = {
  kind: number
  x: number
  y: number
  r: number
  left: number
  right: number
  floor: number
  large: boolean
  lateral_trap: boolean
  trapped: number
}
type BoardData = {
  width: number
  height: number
  tick: number
  estimated: boolean
  total: number
  action_x?: number
  drop?: number
  diagnostic: Measurements
  metrics: Measurements
  validity: Measurements
  objects: ObjectRow[]
  ladder: number[]
  pairs: { i: number; j: number; blockers: number; score: number }[]
  rays: { x: number[]; height: number[] }[]
}
type Decision = {
  drop_id: number
  cycle_id: number
  tick: number
  raw_score_delta: number
  raw_score_total: number
  action_x: number
  shaping_delta: number
  wait_ticks: number
  merges: number
  clears: number
  terminated: boolean
  truncated: boolean
  [k: string]: number | boolean
}
type Replay = {
  seed: string
  count: number
  offset: number
  frames: BoardData[]
  timeline?: Decision[]
}
type Visual = {
  reference: BoardData
  estimate: BoardData
  episode: number
  tick: number
  reference_bin: number
  estimate_bin: number
  bounds: [number, number]
}
const disk = [
  "#ff9c9e",
  "#e4a5ed",
  "#b9a7fc",
  "#8eb4ff",
  "#64c4ee",
  "#4ecfc4",
  "#73ce92",
  "#afce74",
  "#e4c265",
  "#f6a26b",
  "#f4879e",
]

function Board({ scene, title, x }: { scene: BoardData; title: string; x?: number }) {
  const { objects: objs, height: h, width: w } = scene
  const at = (i: number) => objs[i].x + "," + (h - objs[i].y)
  const [selected, select] = useState(0)
  const o = objs[selected] ?? objs[0]
  const action = x ?? scene.action_x
  const ray = scene.rays[0]
  return (
    <div className="st-board">
      <div className="st-bar">
        <strong>{title}</strong>
        <span>{fmt(scene.tick)} 틱</span>
      </div>
      <svg
        viewBox={[-0.17, -0.68, w + 0.34, h + 1].join(" ")}
        role="img"
        aria-label={title + " 관측 보드"}
      >
        <rect width={w} height={h} fill="var(--base)" />
        <path
          d={"M0 0V" + h + "H" + w + "V0"}
          fill="none"
          stroke="var(--muted)"
          strokeWidth=".04"
        />
        <path d={"M0 0H" + w} stroke="var(--red)" strokeWidth=".038" strokeDasharray=".12 .08" />
        <text x={0.06} y={-0.14} fontSize=".2" fill="var(--red)">
          위험선
        </text>
        {action != null && (
          <g>
            <path
              d={"M" + action + " -.6v" + (h + 0.6)}
              stroke="var(--blue)"
              strokeWidth=".024"
              strokeDasharray=".08 .06"
            />
            <path d={"M" + (action - 0.12) + " -.56h.24l-.12 .21Z"} fill="var(--blue)" />
          </g>
        )}
        {objs.map((q, i) => (
          <g key={i} onPointerEnter={() => select(i)} onClick={() => select(i)}>
            <circle
              cx={q.x}
              cy={h - q.y}
              r={q.r}
              fill={disk[q.kind]}
              fillOpacity={q === o ? 0.96 : 0.75}
              stroke={q.lateral_trap ? "var(--red)" : q.large ? "var(--amber)" : "var(--nav)"}
              strokeWidth={q.large || q.lateral_trap ? 0.066 : 0.025}
            />
            <text
              x={q.x}
              y={h - q.y + 0.069}
              textAnchor="middle"
              fill="#122135"
              fontWeight={750}
              fontSize=".207"
            >
              {q.kind + 1}
            </text>
            <title>
              {q.kind + 1}단계 · 끼임 {fmt(q.trapped, 3)}
            </title>
          </g>
        ))}
        <g pointerEvents="none">
          {ray && (
            <polyline
              points={ray.x.map((x, i) => x + "," + (h - ray.height[i])).join(" ")}
              stroke="var(--violet)"
              fill="none"
              strokeWidth=".037"
            />
          )}
          {scene.pairs.map(
            (p, i) =>
              objs[p.i] &&
              objs[p.j] && (
                <polyline
                  key={i}
                  points={at(p.i) + " " + at(p.j)}
                  stroke={p.blockers ? "var(--red)" : "var(--mint)"}
                  strokeWidth=".055"
                  strokeDasharray={p.blockers ? ".09 .07" : undefined}
                  fill="none"
                />
              ),
          )}
          {scene.ladder.length > 1 && (
            <polyline
              points={scene.ladder.map(at).join(" ")}
              fill="none"
              stroke="var(--amber)"
              strokeWidth=".08"
            />
          )}
          {o && (
            <g stroke="var(--ink)" fill="none" strokeWidth=".02">
              <path
                d={
                  "M0 " +
                  (h - o.y) +
                  "h" +
                  (o.x - o.r) +
                  " M" +
                  (o.x + o.r) +
                  " " +
                  (h - o.y) +
                  "H" +
                  w +
                  " M" +
                  o.x +
                  " " +
                  (h - o.y + o.r) +
                  "V" +
                  h
                }
                strokeDasharray=".08 .055"
              />
              <circle cx={o.x} cy={h - o.y} r={o.r + 0.035} />
            </g>
          )}
        </g>
      </svg>
      <div className="st-dist">
        {o
          ? o.kind +
            1 +
            "단계 · 왼쪽 " +
            fmt(o.left * w) +
            " / 오른쪽 " +
            fmt(o.right * w) +
            " / 바닥 " +
            fmt(o.floor * h)
          : "빈 보드"}
      </div>
      <div className="st-bars">
        {Object.entries(component).map(([key, text]) => (
          <div key={key}>
            <span>{text}</span>
            <span className="st-rail">
              <i style={{ width: (scene.metrics[key] ?? 0) * 100 + "%" }} />
            </span>
            <b>{fmt(scene.metrics[key], 3)}</b>
          </div>
        ))}
      </div>
      <div className="st-dist">
        E {fmt(scene.total, 3)} · 위험선 여유 {fmt(scene.diagnostic.margin, 3)} · 제외{" "}
        {fmt(scene.validity.rejected)}
      </div>
    </div>
  )
}

function Key() {
  return (
    <div className="st-legend">
      <span style={{ color: "var(--mint)" }}>━ 접근 가능</span>
      <span style={{ color: "var(--red)" }}>┄ 막힌 짝 · 끼임 후보 테두리</span>
      <span style={{ color: "var(--amber)" }}>━ 연쇄 · 큰 토큰 테두리</span>
      <span style={{ color: "var(--violet)" }}>━ 낙하 높이</span>
      <span style={{ color: "var(--blue)" }}>▼ 선택 위치</span>
    </div>
  )
}

function Ruler({
  value,
  max,
  change,
}: {
  value: number
  max: number
  change: (n: number) => void
}) {
  return (
    <div className="st-ruler">
      <button disabled={value <= 0} onClick={() => change(value - 1)} aria-label="이전 관측">
        ‹
      </button>
      <input
        type="range"
        min={0}
        max={max}
        step={1}
        aria-label="관측 시점"
        value={value}
        onChange={(e) => change(+e.target.value)}
      />
      <button disabled={value >= max} onClick={() => change(value + 1)} aria-label="다음 관측">
        ›
      </button>
      <strong>
        {value + 1} / {max + 1}
      </strong>
    </div>
  )
}

export function VisualOverlay({ study }: { study: Study }) {
  const [index, choose] = useState(0)
  const [mode, set] = useState("both")
  const { data, error } = useRead<Visual>("strategy/" + study.job.id + "/replay?offset=" + index)
  const position = (a: number) =>
    data ? data.bounds[0] + ((data.bounds[1] - data.bounds[0]) * a) / 511 : undefined
  return (
    <Panel
      title="동일 화면의 GT와 CNN 추정"
      action={
        <Pick
          current={mode}
          onPick={set}
          label="입력 관측"
          options={{ both: "좌우 비교", reference: "GT", estimate: "CNN" }}
        />
      }
    >
      <Ruler value={index} max={(study.frames ?? 1) - 1} change={choose} />
      <Key />
      {data ? (
        <div className="st-boards">
          {mode !== "estimate" && (
            <Board
              scene={data.reference}
              x={position(data.reference_bin)}
              title={"GT · " + data.reference_bin + "번"}
            />
          )}
          {mode !== "reference" && (
            <Board
              scene={data.estimate}
              x={position(data.estimate_bin)}
              title={"CNN · " + data.estimate_bin + "번"}
            />
          )}
        </div>
      ) : (
        <Empty>{error ?? "실측 자료를 읽는 중…"}</Empty>
      )}
      <p className="st-note">
        녹화한 검증 화면을 두 입력으로 해석했습니다. 추정 정책의 전체 경기 결과는 관측 교란 평가와
        구분합니다.
      </p>
    </Panel>
  )
}

function useReplay(study: Study | undefined, index: number) {
  const route = study ? "strategy/" + study.job.id + "/replay" : undefined
  const offset = Math.floor(index / 12) * 12
  const first = useRead<Replay>(route)
  const next = useRead<Replay>(
    route && offset > 0 && offset < (first.data?.count ?? 0)
      ? route + "?offset=" + offset
      : undefined,
  )
  const page = offset ? next.data : first.data
  const frame = index < 0 ? undefined : page?.frames[index - offset]
  return {
    seed: first.data?.seed,
    timeline: first.data?.timeline ?? [],
    frame,
    count: first.data?.count ?? 0,
    error: next.error ?? first.error,
  }
}

export function PairedOverlay({ studies }: { studies: Study[] }) {
  const [index, choose] = useState(0),
    [align, setAlign] = useState("drops"),
    [metric, setMetric] = useState("e_before")
  const primary = studies[0]
  const same = studies
    .slice(1)
    .find(
      (d) =>
        d.replay &&
        d.job.panel === primary.job.panel &&
        d.games[0]?.seed === primary.games[0]?.seed,
    )
  const a = primary.games[0],
    b = same?.games[0]
  const opts: Record<string, string> = { drops: "투하 순서" }
  if (a?.first_high_stage_drop && b?.first_high_stage_drop)
    opts.first_high_stage_drop = "첫 최고 단계"
  if (a?.first_clear_drop && b?.first_clear_drop) opts.first_clear_drop = "첫 제거"
  const key = align in opts ? align : "drops"
  const diff =
    b && key !== "drops" ? Number(b[key as keyof Game]) - Number(a[key as keyof Game]) : 0
  const left = useReplay(primary, index),
    right = useReplay(same, index + diff)
  const count = Math.min(left.count, left.timeline.length)
  const cur = left.timeline[index]
  useEffect(() => {
    if (key !== align) setAlign("drops")
  }, [key, align])
  const events = left.timeline.flatMap((r) =>
    r.clears || r.terminated || r.truncated || r.merges ? [r] : [],
  )
  const metrics = {
    e_before: "보정 전 E",
    ...Object.fromEntries(Object.entries(component).map(([k, v]) => ["before_" + k, v])),
  }
  const series = (key: string, color: string, title: string) => ({
    color,
    title,
    points: left.timeline.map((r) => ({ x: r.drop_id, y: Number(r[key]) })),
  })
  return (
    <Panel
      title={"첫 경기 · 시드 " + (a?.seed ?? "—")}
      action={same && <Pick current={key} onPick={setAlign} options={opts} label="정렬 기준" />}
    >
      {left.error ? (
        <Empty>{left.error}</Empty>
      ) : !count ? (
        <Empty>관측 기록을 읽는 중…</Empty>
      ) : (
        <>
          <Ruler value={index} max={count - 1} change={choose} />
          <div className="st-marks" aria-label="투하별 합성·제거와 종료">
            {events.map((d) => (
              <button
                key={d.drop_id}
                style={{
                  left: ((d.drop_id - 1) / Math.max(count - 1, 1)) * 100 + "%",
                  background:
                    d.terminated || d.truncated
                      ? "var(--red)"
                      : d.clears
                        ? "var(--amber)"
                        : d.merges > 1
                          ? "var(--mint)"
                          : "var(--line)",
                }}
                title={d.drop_id + "회 · 합성 " + d.merges + " · 제거 " + d.clears}
                onClick={() => choose(d.drop_id - 1)}
              />
            ))}
          </div>
          <p className="st-note">
            합성 · <span className="st-accent">연쇄</span> ·{" "}
            <span style={{ color: "var(--amber)" }}>제거</span> ·{" "}
            <span style={{ color: "var(--red)" }}>종료</span>　선택한 투하 직전의 보드와 투하 결과를
            표시합니다.
          </p>
          {cur && (
            <div className="st-strip">
              <span>
                누적 <b>{fmt(cur.raw_score_total)}</b>
              </span>
              <span>
                점수 증가 <b>{cur.raw_score_delta}</b>
              </span>
              <span>
                보정량 <b>{fmt(cur.shaping_delta, 5)}</b>
              </span>
              <span>
                대기 <b>{cur.wait_ticks} 틱</b>
              </span>
              <span>
                합성 <b>{cur.merges}회</b>
              </span>
              <span>
                제거 <b>{cur.clears}회</b>
              </span>
            </div>
          )}
          <Key />
          <div className="st-boards">
            {left.frame ? (
              <Board scene={left.frame} title={nameOf(primary.job)} />
            ) : (
              <Empty>보드 확인 중…</Empty>
            )}
            {same &&
              (right.frame && left.seed === right.seed ? (
                <Board scene={right.frame} title={nameOf(same.job)} />
              ) : (
                <Empty>
                  {right.error ??
                    (index + diff < 0 || index + diff >= right.count
                      ? "해당 시점의 기록 없음"
                      : "보드 확인 중…")}
                </Empty>
              ))}
          </div>
          <div className="st-grid">
            <div>
              <div className="st-bar">
                <b>공간 지표</b>
                <Pick label="공간 지표" current={metric} onPick={setMetric} options={metrics} />
              </div>
              <Plot
                series={[series(metric, "var(--mint)", "공간 지표")]}
                xlabel="투하 순서"
                label="공간 지표"
                fixed
              />
            </div>
            <div>
              <div className="st-bar">
                <b>투하별 보정량</b>
                <span>정규화 단위</span>
              </div>
              <Plot
                series={[series("shaping_delta", "var(--amber)", "보정량")]}
                xlabel="투하 순서"
                label="보정량"
                baseline
              />
            </div>
          </div>
          <p className="st-note">
            보드의 E는 공통 가중치 기준이며, 시계열에는 학습에 사용한 가중치를 적용했습니다. 시간
            순서는 고정 투하 모델의 결정 단위입니다.
          </p>
        </>
      )}
    </Panel>
  )
}
