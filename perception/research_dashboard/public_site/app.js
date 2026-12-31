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
  recheck: "멈춘 장면 재검증",
  training: "화면 인식 학습",
  val: "화면 인식 검증",
  test: "화면 인식 시험",
  learning: "위치 선택 학습",
  random: "무작위 플레이",
  actor: "상태 입력 평가",
  rgb: "웹 화면 플레이",
  film: "영상 대조 및 저장",
  export: "모델 내보내기",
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
    item.append(
      node("strong", "다음 실험 대기 중", "empty"),
      node("small", "새 작업이 시작되면 진행 상황이 여기에 표시됩니다."),
    )
    list.push(item)
  }
  for (const a of d.active) {
    const item = node("div", null, "job"),
      header = node("div", null, "jobline")
    const title = labels[a.kind]
    header.append(node("strong", title))
    const progress = a.total > 0 && a.done != null && units[a.unit]
    header.append(
      node("b", progress ? fmt(a.done) + " / " + fmt(a.total) + units[a.unit] : "준비 중"),
    )
    item.append(header)
    if (progress) item.append(meter(a.done, a.total, title))
    if (a.kind === "rgb" && Number.isFinite(a.score)) {
      const current = node("p", null, "current")
      current.append(
        node("strong", fmt(a.score)),
        document.createTextNode("점 · " + fmt(a.decisions) + "회 투하"),
      )
      item.append(current)
      item.append(node("small", "마지막 화면부터 선택까지 " + fmt(a.end_to_end_ms) + " ms"))
    } else if (a.kind === "rgb" && Number.isFinite(a.score_mean)) {
      item.append(node("small", "현재까지 평균 " + fmt(a.score_mean) + "점"))
    } else if (a.kind === "film" && Number.isFinite(a.score)) {
      item.append(node("small", "재생 중인 구간 " + fmt(a.score) + "점"))
    } else if (a.at) item.append(node("small", "최근 작업 신호 " + clock(a.at)))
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
function recent(history) {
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
    for (const [i, text] of [
      stamp,
      fmt(item.terminal) + " / " + fmt(item.episodes),
      fmt(item.score_mean),
      fmt(item.episodes - item.terminal),
      fmt(item.illegal),
    ].entries()) {
      const cell = node("td", text)
      cell.dataset.column = ["완료 시각", "완주 / 시도", "평균 점수", "중단", "잘못된 투하"][i]
      row.append(cell)
    }
    list.push(row)
  }
  el("history").hidden = !list.length
  el("rows").replaceChildren(...list)
}
function render(d) {
  const r = d.results,
    w = r.rgb
  put("average", fmt(w?.score_mean))
  put("peak", fmt(w?.score_max))
  put("episodes", fmt(w?.terminal))
  put("illegal", fmt(w?.illegal))
  put(
    "scoreInfo",
    w
      ? (w.episodes === 1 ? "첫 완주 1판" : "최근 " + fmt(w.episodes) + "판 평가") +
          " · 판단 지연 p95 " +
          fmt(w.decision_p95_ms) +
          " ms"
      : "웹 화면 평가를 기다리는 중입니다.",
  )
  jobs(d)
  recent(d.recent)
  compare(r)
  if (JSON.stringify(samples) !== JSON.stringify(d.curve)) {
    samples = d.curve
    plot()
  }
  put(
    "plotInfo",
    samples.length
      ? "누적 투하 " + fmt(samples.at(-1).decisions) + "회 · 가로축은 학습한 투하 횟수"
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
  put("status", "실시간")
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
