import { useEffect, useState } from "react"
import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react"
import type { Job } from "./api"
import { busy, fmt, useRead } from "./api"
import { Empty, Facts, Panel, Table } from "./ui"

type Board = {
  objects: number[][]
  current: number
  next: number
  danger: number
  width: number
  height: number
  radii: number[]
}
type Branch = {
  action: number
  visits: number
  outcomes: { token: number; count: number; next_actions: number[][] }[]
}
type Root = {
  step: number
  tick: number
  action: number
  board: Board
  score: number
  visits: number[]
  q: (number | null)[]
  relative: (number | null)[]
  prior: number[]
  outcomes: Record<string, number>[]
  tree: Branch[]
  depth: number
  nodes: number
  simulations: number
  latency_ms: number
  restore_ms: number
  steps_ms: number
  inference_ms: number
}
type Replay = { root: Root | null; available: number; live: boolean }
function PublicBoard({ b }: { b: Board }) {
  const w = 240,
    h = (240 * b.height) / b.width
  return (
    <div className="board">
      <div className="row between">
        <span>
          현재 <b>{b.current}</b>
        </span>
        <span>
          다음 <b>{b.next}</b>
        </span>
      </div>
      <svg role="img" aria-label="공개 상태 보드" viewBox={"0 0 " + w + " " + h}>
        {b.objects.map(([x, y, t, vx, vy], i) => (
          <g key={i} transform={"translate(" + x * w + "," + (1 - y) * h + ")"}>
            <title>
              {[t, "x " + fmt(x), "y " + fmt(y), "vx " + fmt(vx), "vy " + fmt(vy)].join(" · ")}
            </title>
            <circle
              r={(b.radii[t] / b.width) * w}
              fill={"hsl(" + ((165 + t * 37) % 360) + " 56% 66%)"}
            />
            <text y="3" fontSize={9} fontWeight={700} textAnchor="middle" fill="#0f1a24">
              {t}
            </text>
          </g>
        ))}
      </svg>
      <div className="row between muted">
        <span>위험 타이머</span>
        <b>{fmt(b.danger, 4)}</b>
      </div>
    </div>
  )
}
const names = { visits: "방문", q: "Q", relative: "상대 가치", prior: "사전 확률" }
function BarChart({ root: r }: { root: Root }) {
  const [kind, choose] = useState<keyof typeof names>("visits")
  const [action, pick] = useState<number>()
  const selected = action ?? r.action
  const arr = r[kind]
  const max = Math.max(...arr.map((x) => Math.abs(x ?? 0)), 1e-6)
  const negative = arr.some((v) => v != null && v < 0)
  return (
    <>
      <div className="tabs">
        {(Object.keys(names) as (keyof typeof names)[]).map((k) => (
          <button key={k} aria-pressed={kind === k} onClick={() => choose(k)}>
            {names[k]}
          </button>
        ))}
      </div>
      <div className="bins">
        {arr.map((v, i) => (
          <button
            key={i}
            aria-label={"행동 " + i + " · " + fmt(v, 4)}
            title={"#" + i + " · " + fmt(v, 4)}
            className={(i === r.action ? "best " : "") + (i === selected ? "current" : "")}
            onClick={() => pick(i)}
          >
            <i
              style={{
                height: (Math.abs(v ?? 0) / max) * (negative ? 48 : 94) + "%",
                bottom: negative ? "50%" : "0",
                transform: (v ?? 0) < 0 ? "translateY(100%)" : "",
              }}
            />
          </button>
        ))}
      </div>
      <div className="row between axis">
        <span>0</span>
        <b>선택 행동 #{r.action}</b>
        <span>{arr.length - 1}</span>
      </div>
      <Table headers={["행동", "방문", "Q", "상대 가치", "사전 확률"]}>
        <tr>
          <td>#{selected}</td>
          <td>{r.visits[selected]}</td>
          <td>{fmt(r.q[selected], 3)}</td>
          <td>{fmt(r.relative[selected], 3)}</td>
          <td>{fmt(r.prior[selected], 4)}</td>
        </tr>
      </Table>
      <p className="hint">
        다음 유형별 관측 횟수　
        {Object.entries(r.outcomes[selected] ?? {})
          .map(([t, n]) => "#" + t + " × " + n)
          .join("　") || "방문 기록 없음"}
      </p>
    </>
  )
}
function Tree({ rows }: { rows: Branch[] }) {
  const [expanded, set] = useState<number>()
  return (
    <Panel title="탐색 트리" action={<span className="muted">방문 상위 8개 행동</span>}>
      {rows.length ? (
        <div className="tree">
          {rows.map((b) => (
            <div key={b.action}>
              <button
                aria-expanded={expanded === b.action}
                onClick={() => set(expanded === b.action ? undefined : b.action)}
              >
                <ChevronRight />
                투하 #{b.action} <small>{b.visits} 방문</small>
              </button>
              {expanded === b.action && (
                <ul>
                  {b.outcomes.map((o, i) => (
                    <li key={i}>
                      유형 {o.token} · {o.count}회
                      <ul>
                        {o.next_actions.map(([a, n, q]) => (
                          <li key={a}>
                            투하 #{a} · {n} 방문 · Q {fmt(q, 2)}
                          </li>
                        ))}
                      </ul>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ))}
        </div>
      ) : (
        <p className="hint">트리 기록이 없는 결정입니다. 4의 배수인 결정에서 확인하세요.</p>
      )}
    </Panel>
  )
}
export function SearchReplay({ j }: { j: Job }) {
  const [ep, select] = useState(0)
  const [step, set] = useState<number>()
  const [playing, play] = useState(false)
  const { data, error } = useRead<Replay>(
    "mcts/" + j.job_id + "/roots?episode=" + ep + (step != null ? "&step=" + step : ""),
    step == null && busy(j) ? 500 : 0,
  )
  const r = data?.root
  const [last, remember] = useState<Replay>()
  useEffect(() => {
    if (data) remember(data)
  }, [data])
  useEffect(() => {
    if (!playing || !r || !data) return
    if (r.step + 1 >= data.available) {
      play(false)
      return
    }
    const timer = window.setTimeout(() => set(r.step + 1), 420)
    return () => clearTimeout(timer)
  }, [playing, r, data])
  const root = r ?? (!data && !error ? last?.root : null)
  const max = Math.max(0, (data ?? last)?.available ?? 1) - 1
  const seek = (n: number) => {
    play(false)
    set(n)
  }
  return (
    <>
      <Panel
        title={data?.live ? "실시간 공개 상태" : "결정 리플레이"}
        action={
          <select
            aria-label="게임 선택"
            value={ep}
            onChange={(e) => {
              select(Number(e.target.value))
              set(undefined)
              play(false)
              remember(undefined)
            }}
          >
            <option value={0}>게임 1</option>
            <option value={1}>게임 2</option>
          </select>
        }
      >
        {root ? (
          <>
            <div className="toolbar replaybar">
              <button
                className="icon"
                aria-label="이전 결정"
                disabled={!root.step || data?.live}
                onClick={() => seek(root.step - 1)}
              >
                <ChevronLeft />
              </button>
              <button
                className="icon"
                aria-label={playing ? "멈춤" : "재생"}
                disabled={data?.live}
                onClick={() => {
                  if (root.step >= max) set(0)
                  play(!playing)
                }}
              >
                {playing ? <Pause /> : <Play />}
              </button>
              <button
                className="icon"
                aria-label="다음 결정"
                disabled={root.step >= max || data?.live}
                onClick={() => seek(root.step + 1)}
              >
                <ChevronRight />
              </button>
              <input
                type="range"
                aria-label="결정 위치"
                min={0}
                max={max}
                value={root.step}
                disabled={data?.live}
                onChange={(e) => seek(Number(e.target.value))}
              />
              <b>
                {root.step} / {max}
              </b>
            </div>
            <div className="row wrap inset">
              <code>tick {root.tick}</code>
              <span>점수 {fmt(root.score)}</span>
              <span>탐색 {root.simulations}회</span>
              <span>{root.nodes} 노드</span>
              <span>깊이 {root.depth}</span>
            </div>
            <div className="replay">
              <PublicBoard b={root.board} />
              <div>
                <BarChart root={root} />
                <Facts
                  record={{
                    decision_ms: root.latency_ms,
                    restore_ms: root.restore_ms,
                    step_ms: root.steps_ms,
                    inference_ms: root.inference_ms,
                  }}
                />
              </div>
            </div>
          </>
        ) : (
          <Empty>{error ?? "이 게임의 탐색 기록이 없습니다."}</Empty>
        )}
      </Panel>
      {root && <Tree key={root.step} rows={root.tree} />}
    </>
  )
}
