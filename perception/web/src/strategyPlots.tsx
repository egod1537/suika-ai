import { useState } from "react"
import { fmt } from "./api"
import { Panel, Empty, Table } from "./ui"
import { axes, diagnostics, gates, nameOf, outcomes, palette, scalar } from "./strategyData"
import type { Game, Study } from "./strategyData"

export function Pick({
  current,
  onPick,
  options,
  label,
}: {
  current: string
  onPick: (v: string) => void
  options: Record<string, string>
  label: string
}) {
  return (
    <select aria-label={label} value={current} onChange={(e) => onPick(e.target.value)}>
      {Object.entries(options).map(([k, v]) => (
        <option key={k} value={k}>
          {v}
        </option>
      ))}
    </select>
  )
}

type Dot = { x: number; y: number; low?: number; high?: number; title?: string }
type Series = { title: string; points: Dot[]; color: string }
type Region = { x: number; end: number; color: string }

const tick = (v: number) =>
  Math.abs(v) >= 1e6
    ? fmt(v / 1e6, 2) + "M"
    : Math.abs(v) >= 1e3
      ? fmt(v / 1e3, 1) + "k"
      : fmt(v, 3)

export function Plot({
  series,
  regions = [],
  xlabel,
  label,
  step = false,
  fixed = false,
  baseline = false,
  marks = false,
}: {
  series: Series[]
  regions?: Region[]
  xlabel: string
  label: string
  step?: boolean
  fixed?: boolean
  baseline?: boolean
  marks?: boolean
}) {
  const all = series.flatMap((s) => s.points)
  if (!all.length) return <Empty>관측된 {label} 값이 없습니다.</Empty>
  const min = Math.min(...all.map((p) => p.x)),
    max = Math.max(...all.map((p) => p.x))
  const lo = fixed ? 0 : Math.min(...all.map((p) => p.low ?? p.y), ...(baseline ? [0] : []))
  const hi = fixed ? 1 : Math.max(...all.map((p) => p.high ?? p.y), ...(baseline ? [0] : []))
  const ext = lo === hi ? Math.max(0.1, Math.abs(hi) * 0.08) : 0
  const y0 = lo - ext,
    y1 = hi + ext
  const x = (z: number) => (min === max ? 308 : 66 + (487 * (z - min)) / (max - min))
  const y = (z: number) => 188 - (166 * (z - y0)) / (y1 - y0)
  const at = (q: Dot) => x(q.x) + "," + y(q.y)
  const band = (ps: Dot[]) =>
    ps
      .map((p) => x(p.x) + "," + y(p.high!))
      .concat([...ps].reverse().map((p) => x(p.x) + "," + y(p.low!)))
      .join(" ")
  const segments = (ps: Dot[]) =>
    ps.map((p, i) => (step && i ? x(p.x) + "," + y(ps[i - 1].y) + " " + at(p) : at(p))).join(" ")
  const range = [0, 0.25, 0.5, 0.75, 1]
  return (
    <div className="st-plot">
      <svg viewBox="0 0 584 240" role="img" aria-label={label + " · " + xlabel}>
        {regions.map((r, i) => (
          <rect
            key={i}
            fill={r.color}
            opacity=".14"
            x={x(r.x)}
            y={22}
            width={Math.max(2, x(r.end) - x(r.x))}
            height={166}
          />
        ))}
        {range.map((a) => (
          <g key={a}>
            <path stroke="var(--line)" d={"M66 " + (188 - a * 166) + " H553"} />
            <text x={57} y={192 - a * 166} textAnchor="end">
              {tick(y0 + a * (y1 - y0))}
            </text>
            {(min !== max || a === 0.5) && (
              <text x={x(min + a * (max - min))} y={210} textAnchor="middle">
                {tick(min + a * (max - min))}
              </text>
            )}
          </g>
        ))}
        {lo <= 0 && hi >= 0 && (
          <path d={"M66 " + y(0) + " H553"} stroke="var(--muted)" strokeDasharray="4 4" />
        )}
        {series.map((s, i) => (
          <g key={i}>
            {s.points.length > 1 && s.points.every((q) => q.low != null && q.high != null) && (
              <polygon fill={s.color} fillOpacity=".12" points={band(s.points)} />
            )}
            {!marks && (
              <polyline points={segments(s.points)} stroke={s.color} fill="none" strokeWidth="2" />
            )}
            {s.points.map((q, n) => (
              <g key={n}>
                {marks && (
                  <path
                    d={"M" + x(q.x) + " " + y(0) + " V" + y(q.y)}
                    stroke={q.y >= 0 ? s.color : "var(--red)"}
                    opacity=".6"
                    strokeWidth={2}
                  />
                )}
                {!step && (
                  <circle
                    cx={x(q.x)}
                    cy={y(q.y)}
                    r={s.points.length > 80 ? 1.8 : 3.4}
                    fill={marks && q.y < 0 ? "var(--red)" : s.color}
                    stroke="var(--panel)"
                    strokeWidth=".7"
                  >
                    <title>
                      {s.title} · {q.title ?? fmt(q.x)} · {fmt(q.y, 5)}
                      {q.low != null ? " [" + fmt(q.low) + ", " + fmt(q.high) + "]" : ""}
                    </title>
                  </circle>
                )}
              </g>
            ))}
          </g>
        ))}
        <text x={310} y={232} textAnchor="middle">
          {xlabel}
        </text>
      </svg>
    </div>
  )
}

function points(d: Study, axis: string, metric: string) {
  return d.points.flatMap((p) => {
    const x = scalar(p, axis),
      y = scalar(p, metric)
    if (x == null || y == null) return []
    const ci = metric === "first" ? "clear" : metric
    return [
      {
        x,
        y,
        low: scalar(p, ci + "_low"),
        high: scalar(p, ci + "_high"),
        title: "epoch " + p.epoch + " · " + fmt(x),
      },
    ]
  })
}

export function Learning({ selection }: { selection: Study[] }) {
  const [axis, setAxis] = useState("added_decisions"),
    [metric, setMetric] = useState("mean")
  const [diag, setDiag] = useState("entropy_normalized"),
    [reward, setReward] = useState("shaping_mean")
  const focus = selection[0]
  const data = (key: string) =>
    selection.map((d, i) => ({
      title: nameOf(d.job),
      color: palette[i],
      points: points(d, axis, key),
    }))
  const pos = (e: number) =>
    scalar(
      focus.points.find((p) => p.epoch === e),
      axis,
    )
  const regions = focus.changes.flatMap((q) => {
    const flat = q.status === "plateau"
    if (!flat && !q.interval.length) return []
    const from = flat
      ? pos(q.pre[0])
      : scalar(
          focus.points.find((p) => p.added_decisions === q.interval[0]),
          axis,
        )
    const end = pos(q.epoch)
    return from != null && end != null
      ? [{ x: from, end, color: flat ? "var(--blue)" : "var(--amber)" }]
      : []
  })
  const last = focus.points.at(-1)
  const changes = focus.changes.filter((q) => !["uncertain", "changing"].includes(q.status))
  return (
    <>
      <Panel
        title="검증 점수와 사이클"
        action={
          <div className="st-controls">
            <Pick label="비교 기준" current={axis} onPick={setAxis} options={axes} />
            <Pick label="평가 지표" current={metric} onPick={setMetric} options={outcomes} />
          </div>
        }
      >
        <div className="st-legend">
          {selection.map((d, i) => (
            <span style={{ color: palette[i] }} key={d.job.id}>
              ● {nameOf(d.job)}
            </span>
          ))}
        </div>
        <Plot
          series={data(metric)}
          xlabel={axes[axis]}
          label={outcomes[metric]}
          regions={regions}
        />
        <p className="st-note">
          각 점은 고정 검증 패널의 실측값입니다. 평균과 중앙값은 경기 단위 부트스트랩 95% 구간, 첫
          제거율은 Wilson 95% 구간을 표시합니다. 파란 배경은 선택한 작업의 정체 구간, 주황 배경은
          상승 후보 구간입니다.
        </p>
      </Panel>
      <div className="st-grid">
        <Panel
          title="학습 보상"
          action={
            <Pick
              label="학습 보상"
              current={reward}
              onPick={setReward}
              options={{
                shaping_mean: "평균 보정량",
                base_mean: "정규화한 원점수",
                train_reward_mean: "학습 보상",
                shaping_abs_p95: "절대 보정량 P95",
                strategy_e: "공간 지표 E",
              }}
            />
          }
        >
          <Plot series={data(reward)} xlabel={axes[axis]} label="학습 보상" baseline />
        </Panel>
        <Panel
          title="PPO 진단"
          action={<Pick label="PPO 지표" current={diag} onPick={setDiag} options={diagnostics} />}
        >
          <Plot series={data(diag)} xlabel={axes[axis]} label={diagnostics[diag]} />
          {diag === "critic_loss" && (
            <p className="st-note">보상 정의와 배율이 같은 작업 안에서만 손실을 해석합니다.</p>
          )}
        </Panel>
      </div>
      <Panel
        title="변곡점 검증"
        action={<b className="st-accent">{gates[last?.gate ?? ""] ?? "미판정"}</b>}
      >
        {!focus.changes.length ? (
          <Empty>비교 가능한 연속 평가가 5개 이상 필요합니다.</Empty>
        ) : (
          <>
            <div className="st-note">
              {focus.changes.length}개 창 중 정체{" "}
              {focus.changes.filter((q) => q.status === "plateau").length}개 · 판정 보류{" "}
              {focus.changes.filter((q) => q.status === "uncertain").length}개 · 독립 확인 대기{" "}
              {focus.changes.filter((q) => q.status === "needs_fresh").length}개
            </div>
            <Table
              headers={[
                "에포크",
                "판정",
                "기준 에포크",
                "결정 수 구간",
                "중앙값 변화",
                "지속 횟수",
              ]}
            >
              {(changes.length ? changes : focus.changes.slice(-5))
                .slice(-12)
                .reverse()
                .map((q, i) => (
                  <tr key={i}>
                    <td>{q.epoch}</td>
                    <td>{gates[q.status] ?? q.status}</td>
                    <td>{q.pre.length ? q.pre[0] + " – " + q.pre.at(-1) : "—"}</td>
                    <td>{q.interval.map((v) => fmt(v)).join(" – ") || "—"}</td>
                    <td>
                      {q.growth != null
                        ? fmt(q.growth * 100) + "%"
                        : q.slope != null
                          ? fmt(q.slope * 100) + "% / 10만"
                          : "—"}
                    </td>
                    <td>{q.persistence ?? "—"}</td>
                  </tr>
                ))}
            </Table>
          </>
        )}
      </Panel>
    </>
  )
}

function km(games: Game[]) {
  const live = new Map<number, { over: number; cut: number }>()
  for (const g of games) {
    const a = live.get(g.drops) ?? { over: 0, cut: 0 }
    if (g.termination === "gameover") a.over++
    else a.cut++
    live.set(g.drops, a)
  }
  let n = games.length,
    s = 1
  const path = [{ x: 0, y: 1 }]
  for (const [x, { over, cut }] of [...live].sort((a, b) => a[0] - b[0])) {
    s *= 1 - over / n
    n -= over + cut
    path.push({ x, y: s })
  }
  return path
}

function ecdf(games: Game[]) {
  return [...games]
    .sort((a, b) => a.score - b.score)
    .map((g, i) => ({ x: g.score, y: (i + 1) / games.length }))
}

function reach(
  games: Game[],
  field: "first_high_stage_drop" | "first_clear_drop" | "second_clear_drop",
) {
  const times = games.flatMap((r) => (r[field] != null ? [r[field]!] : [])).sort((a, b) => a - b)
  const n = times.length
  if (!n) return "0 / " + games.length
  const median = (times[Math.floor(n / 2)] + times[Math.floor((n - 1) / 2)]) / 2
  return n + " / " + games.length + " · 중앙 " + fmt(median) + "회"
}

export function Outcomes({ studies }: { studies: Study[] }) {
  const focus = studies[0]
  const games = focus.games
  if (!games.length) return null
  const comparable = studies.filter(
    (d) =>
      d.job.panel === focus.job.panel &&
      d.games.length === games.length &&
      d.games.every((g, i) => g.seed === games[i].seed),
  )
  const base = comparable[1]
  const diff = base
    ? games.map((g, i) => ({ x: i + 1, y: g.score - base.games[i].score, title: "시드 " + g.seed }))
    : []
  const paired = diff.length ? diff.reduce((a, q) => a + q.y, 0) / diff.length : 0
  const lines = (fn: typeof km) =>
    comparable.map((d) => ({
      title: nameOf(d.job),
      color: palette[studies.indexOf(d)],
      points: fn(d.games),
    }))
  return (
    <>
      <Panel title="최고 단계와 제거 시점">
        <Table
          headers={[
            "정책 · 학습 시드",
            "최고 단계",
            "첫 제거",
            "두 번째 제거",
            "제거 / 1,000회",
            "검열",
            "오류",
          ]}
        >
          {comparable.map((d, i) => {
            const n = d.games.reduce((a, g) => a + g.drops, 0)
            return (
              <tr key={i}>
                <td style={{ color: palette[studies.indexOf(d)] }}>{nameOf(d.job)}</td>
                <td>
                  {d.job.panel === "val"
                    ? d.games.filter((g) => g.top).length + " / " + d.games.length
                    : reach(d.games, "first_high_stage_drop")}
                </td>
                <td>
                  {d.job.panel === "val"
                    ? d.games.filter((g) => g.number_removed).length + " / " + d.games.length
                    : reach(d.games, "first_clear_drop")}
                </td>
                <td>
                  {d.job.panel === "val"
                    ? d.games.filter((g) => g.number_removed > 1).length + " / " + d.games.length
                    : reach(d.games, "second_clear_drop")}
                </td>
                <td>
                  {n ? fmt(d.games.reduce((a, g) => a + 1000 * g.number_removed, 0) / n) : "—"}
                </td>
                <td>{d.games.filter((g) => g.termination !== "gameover").length}</td>
                <td>
                  {
                    d.games.filter((g) =>
                      ["error", "evaluation_budget", "observation_failure"].includes(g.termination),
                    ).length
                  }
                </td>
              </tr>
            )
          })}
        </Table>
        <p className="st-note">
          도달 경기 수 / 전체 경기 수. 도달 시점은 성공한 경기의 투하 횟수입니다. 미도달에는
          게임오버와 검열이 모두 포함됩니다.
        </p>
        {comparable.length < studies.length && (
          <p className="st-note">패널 또는 경기 시드가 다른 작업은 쌍 비교에서 제외했습니다.</p>
        )}
      </Panel>
      <div className="st-grid">
        <Panel title="원점수 누적분포">
          <Plot series={lines(ecdf)} xlabel="원점수" label="누적확률" fixed step />
        </Panel>
        <Panel title="게임오버까지 생존율">
          <Plot series={lines(km)} xlabel="투하 횟수" label="Kaplan–Meier 생존율" fixed step />
        </Panel>
      </div>
      {base && (
        <Panel
          title="같은 시드의 점수 차이"
          action={
            <b className="st-accent">
              평균 {paired > 0 ? "+" : ""}
              {fmt(paired)}
            </b>
          }
        >
          <p className="st-note">
            {nameOf(focus.job)} − {nameOf(base.job)} · {diff.filter((p) => p.y > 0).length}승 /{" "}
            {diff.length}경기
          </p>
          <Plot
            series={[{ title: "차이", points: diff, color: palette[0] }]}
            xlabel="공통 시드 순서"
            label="점수 차이"
            marks
            baseline
          />
        </Panel>
      )}
    </>
  )
}
