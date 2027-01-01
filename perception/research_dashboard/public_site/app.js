"use strict"
const el = (id) => document.getElementById(id)
function put(id, value) {
  el(id).textContent = value
}
function node(tag, value, cls) {
  const n = document.createElement(tag)
  if (value != null) n.textContent = value
  if (cls) n.className = cls
  return n
}
const fmt = (x) =>
  Number.isFinite(x) ? x.toLocaleString("ko-KR", { maximumFractionDigits: 2 }) : "—"
const percent = (x) => (Number.isFinite(x) ? fmt(100 * x) + "%" : "—")
const clock = (x) =>
  new Date(x * 1000).toLocaleTimeString("ko-KR", { hour12: false, timeZone: "Asia/Seoul" })
const labels = {
  data: "웹 화면 수집",
  camera: "브라우저 검증",
  study_check: "학습 전 GPU 검사",
  recheck: "멈춘 장면 재검증",
  training: "화면 인식 학습",
  val: "화면 인식 검증",
  test: "화면 인식 시험",
  learning: "정책 학습",
  random: "무작위 플레이",
  actor: "상태 입력 평가",
  rgb: "웹 화면 플레이",
  film: "영상 대조 및 저장",
  export: "모델 내보내기",
}
const policyNames = {
  surface: "표면 높이",
  set: "Deep Sets",
  attention: "Set Transformer",
  query: "행동별 어텐션",
  graph: "그래프 신경망",
  wait: "투하와 대기",
  timed: "고정 대기 · 시간 할인",
  wait_bias: "대기 탐색",
  long_hold: "고정 대기 50틱",
  flanks: "양옆 착지 공간",
  profile: "보드 높이 분포",
  value_surface: "가치망의 보드 높이 정보",
  pooled: "기존 인코더 · 위치 특징 제외",
  set_surface: "Deep Sets · 투하 지형",
  attention_surface: "Transformer · 투하 지형",
  query_surface: "Action Query · 투하 지형",
  graph_surface: "GNN · 투하 지형",
  curriculum: "중간 보드 혼합",
  aux: "보조 예측",
  geometry: "공간 관계",
  horizon: "장기 보상",
  cycles: "사이클 보상",
  features: "관측 특징",
  imitation: "모방 사전학습",
  optimization: "PPO 학습 설정",
  continuation: "PPO 추가학습",
  geometry_noise: "공간 관계 · 인식 오차",
  combined: "결합 정책",
  neighbors: "주변 과일",
  noise: "표면 높이 · 인식 오차",
  neighbors_noise: "주변 과일 · 인식 오차",
}
const units = {
  episodes: "판",
  decisions: "회",
  steps: "단계",
  epochs: "회",
  epoch: "회",
  windows: "구간",
  samples: "개",
  frames: "장",
  games: "판",
  batches: "묶음",
}
function meter(v, max, label) {
  const p = node("progress")
  p.max = Math.max(max, 1)
  p.value = v
  p.setAttribute("aria-label", label)
  return p
}
function jobs(d) {
  put("queue", "대기 " + fmt(d.queued) + "건")
  const list = []
  if (!d.active.length) {
    const item = node("div", null, "job")
    if (d.suspended) {
      item.append(
        node("strong", "안전 점검 중", "empty"),
        node("small", clock(d.suspended.at) + "에 자원 보호를 위해 작업을 중단했습니다."),
      )
      const stop = d.suspended
      if (stop.completed)
        item.append(
          node(
            "small",
            "웹 평가 " +
              fmt(stop.total) +
              "판 중 " +
              fmt(stop.completed) +
              "판 완주 · 평균 " +
              fmt(stop.completed_mean) +
              "점",
          ),
        )
      if (stop.decisions)
        item.append(
          node("small", "정책 학습 " + fmt(stop.decisions) + " / " + fmt(stop.target) + "회"),
        )
    } else {
      item.append(
        node("strong", "다음 실험 대기 중", "empty"),
        node("small", "새 작업이 시작되면 진행 상황이 여기에 표시됩니다."),
      )
    }
    list.push(item)
  }
  for (const a of d.active) {
    const item = node("div", null, "job"),
      header = node("div", null, "jobline")
    const tag = a.batch ? " · " + fmt(a.batch) + " / 5 묶음" : ""
    const title = (a.reference ? "같은 조건의 상태 입력 평가" : labels[a.kind]) + tag
    header.append(node("strong", title))
    const progress = a.total > 0 && a.done != null && units[a.unit]
    header.append(
      node("b", progress ? fmt(a.done) + " / " + fmt(a.total) + units[a.unit] : "준비 중"),
    )
    item.append(header)
    if (progress) item.append(meter(a.done, a.total, title))
    if (a.kind === "learning" && Number.isFinite(d.training?.samples_s) && progress) {
      const left = Math.ceil(Math.max(0, a.total - a.done) / d.training.samples_s / 60)
      item.append(
        node(
          "small",
          percent(a.done / a.total) +
            " 진행 · 초당 " +
            fmt(Math.round(d.training.samples_s)) +
            "회 학습",
        ),
      )
      item.append(
        node("small", left > 0 ? "최근 처리 속도 기준 약 " + fmt(left) + "분 남음" : "마무리 중"),
      )
    } else if (a.kind === "rgb" && Number.isFinite(a.score)) {
      const current = node("p", null, "current")
      current.append(
        node("strong", fmt(a.score)),
        document.createTextNode("점 · " + fmt(a.decisions) + "회 투하"),
      )
      item.append(current)
      item.append(node("small", "마지막 화면부터 선택까지 " + fmt(a.end_to_end_ms) + " ms"))
    } else if (a.kind === "rgb" && Number.isFinite(a.completed_mean)) {
      item.append(node("small", "이번 판을 마쳤습니다."))
    } else if (a.kind === "film" && Number.isFinite(a.score)) {
      item.append(node("small", "재생 중인 구간 " + fmt(a.score) + "점"))
    } else if (a.at) item.append(node("small", "최근 작업 신호 " + clock(a.at)))
    if (a.kind === "rgb" && Number.isFinite(a.completed_mean)) {
      item.append(
        node("small", fmt(a.completed) + "판 완주 · 평균 " + fmt(a.completed_mean) + "점"),
      )
    }
    if (a.kind === "rgb" && a.errors > 0) item.append(node("small", "중단 " + fmt(a.errors) + "판"))
    list.push(item)
  }
  el("jobs").replaceChildren(...list)
}
function compare(r) {
  const rows = []
  const maximum = Math.max(1, ...[r.actor, r.rgb, r.random].map((a) => a?.score_mean ?? 0))
  for (const [key, title] of [
    ["rgb", "웹 화면 입력"],
    ["actor", "게임 상태 입력"],
    ["random", "무작위 투하"],
  ]) {
    const row = node("div", null, "bar-" + key),
      heading = node("div", null, "rowtitle"),
      a = r[key]
    const name = node("span", title)
    name.append(node("small", a ? fmt(a.episodes) + "판" : "평가 전"))
    heading.append(name, node("b", a ? fmt(a.score_mean) + "점" : "—"))
    row.append(heading, meter(a?.score_mean ?? 0, maximum, title))
    rows.push(row)
  }
  el("comparison").replaceChildren(...rows)
  const v = r.rgb
  const paired = v && v.pairs === v.episodes && v.gt_errors === 0 && Number.isFinite(v.gt_score)
  el("paired").hidden = !paired
  if (paired) {
    const diff = v.score_mean - v.gt_score
    put(
      "paired",
      "같은 모델과 시작 조건 " +
        fmt(v.pairs) +
        "판에서 게임 상태 입력은 " +
        fmt(v.gt_score) +
        "점, 웹 화면 입력은 " +
        fmt(v.score_mean) +
        "점이었습니다. 차이는 " +
        (diff > 0 ? "+" : "") +
        fmt(diff) +
        "점입니다.",
    )
  }
}

let lastPositions = ""
function positions(v) {
  const ns = "http://www.w3.org/2000/svg"
  const values = Array.from(
    { length: 16 },
    (_, i) => v?.["placement_" + String(i).padStart(2, "0")],
  )
  const sum = values.reduce((a, b) => a + b, 0)
  const valid =
    values.every((n) => Number.isSafeInteger(n) && n >= 0) &&
    sum > 0 &&
    sum === v?.decisions &&
    v.distinct_targets > 0 &&
    v.distinct_targets <= 512
  el("positions").hidden = !valid
  if (!valid) return
  const key = JSON.stringify([v.at, v.episodes, values, v.distinct_targets])
  if (key === lastPositions) return
  lastPositions = key
  put("used", fmt(v.distinct_targets) + " / 512곳 사용")
  put(
    "positionInfo",
    fmt(v.episodes) +
      "판에서 " +
      fmt(sum) +
      "번 투하했습니다. 막대 하나는 왼쪽부터 이어지는 32개 위치를 나타냅니다.",
  )
  const top = Math.max(...values)
  const peak = values.indexOf(top)
  const items = values.map((n, i) => {
    const button = node("button")
    button.type = "button"
    const graphic = document.createElementNS(ns, "svg")
    graphic.setAttribute("viewBox", "0 0 24 100")
    graphic.setAttribute("preserveAspectRatio", "none")
    graphic.setAttribute("aria-hidden", "true")
    const bar = document.createElementNS(ns, "rect")
    const h = (100 * n) / top
    for (const [k, x] of Object.entries({ x: 0, y: 100 - h, width: 24, height: h, rx: 2 }))
      bar.setAttribute(k, x)
    graphic.append(bar)
    const label =
      fmt(i * 32 + 1) +
      "~" +
      fmt((i + 1) * 32) +
      "번째 위치 · " +
      fmt(n) +
      "회 (" +
      percent(n / sum) +
      ")"
    button.setAttribute("aria-label", label)
    button.append(graphic)
    const choose = () => {
      for (const it of el("bins").children)
        it.setAttribute("aria-pressed", it === button ? "true" : "false")
      put("positionNote", label + (i === peak ? " · 가장 자주 놓은 구간" : ""))
    }
    button.addEventListener("mouseenter", choose)
    button.addEventListener("focus", choose)
    button.addEventListener("click", choose)
    return button
  })
  el("bins").replaceChildren(...items)
  items[peak].click()
}
let samples = []
const chart = el("chart")
function plot() {
  chart.replaceChildren()
  const width = Math.max(245, Math.round(chart.getBoundingClientRect().width)),
    height = 193
  chart.setAttribute("viewBox", "0 0 " + width + " " + height)
  function svg(tag, attrs, text) {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag)
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v)
    if (text != null) n.textContent = text
    chart.append(n)
    return n
  }
  if (!samples.length) {
    svg("text", { x: 6, y: 70 }, "학습 기록을 기다리는 중입니다.")
    return
  }
  const right = width - 12,
    bottom = height - 29,
    top = 13,
    left = 46
  const size = samples.at(-1).decisions
  const high =
    Math.ceil(Math.max(1, ...samples.map((x) => Math.max(x.score_mean, x.val_score ?? 0))) / 400) *
    400
  const X = (n) => left + (n / size) * (right - left),
    Y = (n) => bottom - (n / high) * (bottom - top)
  for (let i = 0; i <= 4; i++) {
    const v = (i * high) / 4,
      y = Y(v)
    svg("path", { d: "M" + left + " " + y + "H" + right, stroke: "#e6ebe4", fill: "none" })
    svg("text", { x: left - 8, y: y + 4, "text-anchor": "end" }, fmt(v))
  }
  for (const i of [0, 0.5, 1])
    svg(
      "text",
      {
        x: X(i * size),
        y: height - 6,
        "text-anchor": i === 1 ? "end" : i === 0 ? "start" : "middle",
      },
      fmt(Math.round(i * size)) + (i === 1 ? "회" : ""),
    )
  const points = samples.map((a) => X(a.decisions) + "," + Y(a.score_mean)).join(" ")
  svg("polygon", {
    points: left + "," + bottom + " " + points + " " + right + "," + bottom,
    fill: "#eff7ef",
  })
  svg("polyline", {
    points,
    fill: "none",
    stroke: "#18785a",
    "stroke-width": 2,
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  })
  for (const a of samples.filter((x) => Number.isFinite(x.val_score))) {
    const circle = svg("circle", {
      cx: X(a.decisions),
      cy: Y(a.val_score),
      r: 4.5,
      fill: "#ef764f",
      stroke: "#fff",
      "stroke-width": 1.5,
    })
    const title = document.createElementNS(circle.namespaceURI, "title")
    title.textContent = fmt(a.decisions) + "회 · 검증 " + fmt(a.val_score) + "점"
    circle.append(title)
  }
}
function recent(history, training = false) {
  const list = []
  for (const item of history) {
    const row = node("tr")
    const stamp = new Date(item.at * 1000).toLocaleString("ko-KR", {
      timeZone: "Asia/Seoul",
      month: "numeric",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    })
    const values = training
      ? [
          stamp + " · " + policyNames[item.mode],
          fmt(item.total_episodes),
          fmt(item.recent_score),
          fmt(item.training_peak),
          fmt(item.top_tier_games),
        ]
      : [
          stamp,
          fmt(item.terminal) + " / " + fmt(item.episodes),
          fmt(item.score_mean),
          fmt(item.episodes - item.terminal),
          fmt(item.illegal),
        ]
    const columns = training
      ? ["완료 시각", "완주", "구간 평균", "최고점", "수박 달성"]
      : ["완료 시각", "완주 / 시도", "평균 점수", "중단", "잘못된 투하"]
    for (const [i, text] of values.entries()) {
      const cell = node("td", text)
      cell.dataset.column = columns[i]
      row.append(cell)
    }
    list.push(row)
  }
  el(training ? "finishedTraining" : "history").hidden = !list.length
  el(training ? "trainingRows" : "rows").replaceChildren(...list)
}
function render(d) {
  const r = d.results,
    w = r.rgb
  const t = d.training
  const learning = d.active.some((a) => a.kind === "learning")
  const highlight =
    learning ||
    (Number.isFinite(t?.recent_score) &&
      !d.active.some((a) => a.kind === "rgb") &&
      (r.learning?.at ?? 0) > (w?.at ?? 0))
  const trainingLabel = t?.recent_games
    ? (learning ? "학습 중 최근 " : "학습 종료 전 ") + fmt(t.recent_games) + "판 평균 점수"
    : "첫 완주를 기다리는 중"
  const mode = policyNames[d.training_mode]
  put("policyKind", mode ? "PPO · " + mode : "PPO")
  put(
    "trainingInput",
    d.training_mode?.includes("noise")
      ? "웹 화면에서 측정한 인식 오차를 시뮬레이터의 과일 관측값에 섞어 학습합니다."
      : "시뮬레이터가 제공한 과일 위치와 종류를 사용한 학습 기록입니다.",
  )
  put("scoreLabel", highlight ? trainingLabel : "웹 화면 플레이 평균 점수")
  put("peakLabel", highlight ? "누적 결정" : "해당 평가 최고점")
  put("peakUnit", highlight ? "회" : "점")
  put("completedLabel", highlight ? "누적 완주" : "완주")
  put("errorLabel", highlight ? "물리 오류" : "잘못된 투하")
  if (highlight) {
    put("average", fmt(t.recent_score))
    put("peak", fmt(t.decisions))
    put("episodes", fmt(t.total_episodes))
    put("illegal", fmt(t.errors))
    put("scoreInfo", "시뮬레이터 학습 기록 · 최근 최대 30개 구간")
  } else {
    put("average", fmt(w?.score_mean))
    put("peak", fmt(w?.score_max))
    put("episodes", fmt(w?.terminal))
    put("illegal", fmt(w?.illegal))
    put(
      "scoreInfo",
      w
        ? (w.episodes === 1 ? "단일 게임 평가" : "최근 " + fmt(w.episodes) + "판 전체 완주") +
            " · 판단 지연 p95 " +
            fmt(w.decision_p95_ms) +
            " ms"
        : "웹 화면 평가를 기다리는 중입니다.",
    )
  }
  const statsAvailable = Number.isFinite(t?.training_peak) && Number.isFinite(t?.top_tier_games)
  el("trainingTotal").hidden = !statsAvailable
  if (statsAvailable)
    put(
      "trainingTotal",
      "학습 최고 " + fmt(t.training_peak) + "점 · 수박 달성 " + fmt(t.top_tier_games) + "판",
    )
  jobs(d)
  const f = r.film
  el("film").hidden = !f
  if (f) {
    const t = Math.round(f.video_seconds)
    put("filmScore", fmt(f.score) + "점")
    put(
      "filmInfo",
      fmt(f.verified_decisions) + "회 투하 · " + Math.floor(t / 60) + "분 " + (t % 60) + "초",
    )
  }
  recent(d.completed_training ?? [], true)
  recent(d.recent)
  compare(r)
  positions(w)
  if (JSON.stringify(samples) !== JSON.stringify(d.curve)) {
    samples = d.curve
    plot()
  }
  put(
    "plotInfo",
    samples.length
      ? "학습 결정 " + fmt(samples.at(-1).decisions) + "회 · 대기를 선택한 경우도 포함합니다."
      : "수집된 구간이 없습니다.",
  )
  const v = r.test ?? r.val
  put(
    "split",
    r.test
      ? "시험 " + fmt(v.frames) + "구간"
      : r.val
        ? "검증 " + fmt(v.frames) + "구간"
        : "평가 전",
  )
  put(
    "data",
    r.data
      ? "수집한 화면 " +
          fmt(r.data.frames) +
          "장 · 4프레임씩 묶은 " +
          fmt(r.data.windows) +
          "개 구간"
      : "수집 결과를 기다리는 중입니다.",
  )
  const stats = []
  for (const [k, title] of [
    ["f1", "과일 검출 F1"],
    ["current_type_accuracy", "현재 과일"],
    ["next_type_accuracy", "다음 과일"],
    ["can_drop_accuracy", "투하 가능 여부"],
    ["score_accuracy", "점수판 숫자"],
  ]) {
    const box = node("div")
    box.append(node("h3", title), node("b", percent(v?.[k])))
    stats.push(box)
  }
  el("stats").replaceChildren(...stats)
  put("stamp", clock(d.at))
  put("status", learning ? "학습 중" : "실시간")
  el("dot").classList.remove("off")
}
async function refresh() {
  try {
    const res = await fetch("/live.json", {
      cache: "no-store",
      credentials: "omit",
      signal: AbortSignal.timeout(6000),
    })
    if (!res.ok) throw Error("no data")
    const d = await res.json()
    const serverTime = Date.parse(res.headers.get("date"))
    if (Number.isFinite(serverTime) && Math.abs(serverTime / 1000 - d.at) > 60)
      throw Error("old data")
    render(d)
  } catch {
    put("status", "갱신 지연")
    el("dot").classList.add("off")
  } finally {
    setTimeout(refresh, document.hidden ? 15000 : 3000)
  }
}
window.addEventListener("resize", plot)
plot()
refresh()
