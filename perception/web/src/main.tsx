import { Classes, Navbar } from "@blueprintjs/core"
import "@blueprintjs/core/lib/css/blueprint.css"
import { useEffect, useState } from "react"
import { createRoot } from "react-dom/client"
import {
  Activity,
  Boxes,
  ChartNoAxesCombined,
  Waypoints,
  ChevronRight,
  CircleAlert,
  Focus,
  House,
  Layers3,
  ListFilter,
  LogOut,
  Menu,
  Moon,
  Network,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react"
import { date, mutate, titles, useRead, useStream } from "./api"
import type { Context, Go, Health, Overview, Page, Profiles } from "./api"
import { Detail, JobsPage, NewJob } from "./jobs"
import { Home, Safety } from "./overview"
import { Research } from "./research"
import { Studies, StudyOverview, useStudies } from "./studies"
import { Strategy } from "./strategy"
import "./styles.css"
import "./console.css"

const pages = {
  overview: House,
  jobs: Layers3,
  studies: ListFilter,
  strategy: Waypoints,
  vision: Focus,
  planning: Boxes,
  policy: Network,
  bench: ChartNoAxesCombined,
  safety: ShieldCheck,
}
function route() {
  const [raw, id] = location.hash.slice(1).split("/")
  const page = Object.hasOwn(pages, raw) ? (raw as Page) : "overview"
  return { page, job: /^j[a-f0-9]{16}$/.test(id) ? id : undefined }
}
const go: Go = (p, id) => {
  location.hash = p + (id ? "/" + id : "")
}
function Logo() {
  return (
    <div className="brand">
      <svg viewBox="0 0 36 36" width={35} height={35} aria-hidden>
        <circle cx={10} cy={23} r={8} fill="currentColor" />
        <circle cx={25} cy={24} r={6} fill="currentColor" fillOpacity=".68" />
        <circle cx={20} cy={9} r={6.5} fill="currentColor" />
        <circle cx={8} cy={21} r={2} fill="var(--nav)" />
      </svg>
      <b>
        Suika <span>Lab</span>
      </b>
    </div>
  )
}
function Console() {
  const [{ page, job }, navigate] = useState(route)
  const [theme, change] = useState(() =>
    localStorage.getItem("palette") === "light" ? "light" : "dark",
  )
  const [revision, revise] = useState(0)
  const [menu, toggle] = useState(false)
  const [newJob, create] = useState(false)
  const [view, open] = useState<string>()
  const [expired, end] = useState(false)
  useEffect(() => {
    const hash = () => {
      navigate(route())
      toggle(false)
      window.scrollTo(0, 0)
    }
    const unauth = () => end(true)
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") toggle(false)
    }
    window.addEventListener("hashchange", hash)
    window.addEventListener("session-ended", unauth)
    window.addEventListener("keydown", key)
    return () => {
      window.removeEventListener("hashchange", hash)
      window.removeEventListener("session-ended", unauth)
      window.removeEventListener("keydown", key)
    }
  }, [])
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    document.documentElement.classList.toggle(Classes.DARK, theme === "dark")
    localStorage.setItem("palette", theme)
  }, [theme])
  const health = useRead<Health>(expired ? undefined : "health", 9000, revision)
  const home = useRead<Overview>(expired ? undefined : "overview", 5500, revision)
  const profiles = useRead<Profiles>(expired ? undefined : "profiles?compact=1", 60000, revision)
  const studies = useStudies(
    !expired && !!health.data && (page === "overview" || page === "studies"),
    revision,
  )
  const stream = useStream(home.data?.seq, home.refresh)
  const refresh = () => revise((n) => n + 1)
  const error = health.error ?? profiles.error ?? home.error
  if (expired || !home.data || !health.data || !profiles.data)
    return (
      <div className="start">
        <Logo />
        <p>{expired ? "세션이 종료되었습니다." : (error ?? "Mac에 연결하는 중…")}</p>
        {(error || expired) && <button onClick={() => location.reload()}>다시 연결</button>}
      </div>
    )
  const ctx: Context = {
    home: home.data,
    health: health.data,
    profiles: profiles.data,
    go,
    open,
    revision,
    refresh,
    create: () => create(true),
  }
  const stale = ctx.home.stale || !ctx.health.connected || !!error
  const link = stream.online && !stale
  return (
    <>
      {menu && <button aria-label="메뉴 닫기" className="shade" onClick={() => toggle(false)} />}
      <aside className={menu ? "show" : ""}>
        <div className="row between">
          <Logo />
          <button className="icon mobile" onClick={() => toggle(false)} aria-label="메뉴 닫기">
            <X />
          </button>
        </div>
        <nav>
          {(Object.keys(pages) as Page[]).map((key) => {
            const Icon = pages[key]
            const heading = (
              { overview: "워크스페이스", studies: "실험", bench: "운영" } as Partial<
                Record<Page, string>
              >
            )[key]
            return (
              <div key={key}>
                {heading && <h4>{heading}</h4>}
                <a
                  href={"#" + key}
                  aria-current={page === key ? "page" : undefined}
                  onClick={() => toggle(false)}
                >
                  <Icon />
                  {titles[key]}
                  {key === "jobs" && !!ctx.home.counts.queued && (
                    <small>{ctx.home.counts.queued}</small>
                  )}
                </a>
              </div>
            )
          })}
        </nav>
        <div className="sidefoot">
          <div className="row">
            <div className="chip">
              <Activity />
            </div>
            <div>
              <b>Mac mini</b>
              <small>M4 · {ctx.health.auth === "ssh" ? "SSH" : "Access"}</small>
            </div>
            {ctx.health.auth === "ssh" && (
              <button
                className="icon push"
                title="로그아웃"
                aria-label="로그아웃"
                onClick={async () => {
                  await mutate("logout", ctx.health.csrf, crypto.randomUUID())
                  location.reload()
                }}
              >
                <LogOut />
              </button>
            )}
          </div>
        </div>
      </aside>
      <main>
        <Navbar className="top">
          <button aria-label="메뉴 열기" className="icon mobile" onClick={() => toggle(true)}>
            <Menu />
          </button>
          <span className="crumb">
            연구 콘솔 <ChevronRight />
          </span>
          <b>{titles[page]}</b>
          <div className="row push">
            <span className={"signal " + (link ? "ok" : "off")}>
              <i />
              {stale ? "갱신 지연" : stream.online ? "실시간" : "재연결 중"}
            </span>
            <time>{date(ctx.home.resources?.timestamp_utc, true)}</time>
            <button className="icon" onClick={refresh} aria-label="새로 고침">
              <RefreshCw />
            </button>
            <button
              className="icon"
              aria-label={theme === "dark" ? "밝은 테마" : "어두운 테마"}
              onClick={() => change(theme === "dark" ? "light" : "dark")}
            >
              {theme === "dark" ? <Sun /> : <Moon />}
            </button>
          </div>
        </Navbar>
        <div className="workspace">
          {(stale || ctx.health.stop_latched) && (
            <div className="notice warn">
              <CircleAlert />
              {ctx.health.stop_latched
                ? "안전 중단 상태입니다. Mac에서 원인을 확인해 주세요."
                : (error ?? "스케줄러 응답이 지연돼 마지막으로 수신한 상태를 표시합니다.")}
            </div>
          )}
          <div className="heading">
            <h1>
              {(
                {
                  overview: "실험 개요",
                  planning: "시뮬레이션 및 MCTS",
                  policy: "정책 학습 및 평가",
                } as Partial<Record<Page, string>>
              )[page] ?? titles[page]}
            </h1>
            {page !== "jobs" && (
              <button className="primary" onClick={ctx.create}>
                <Plus />새 작업
              </button>
            )}
          </div>
          {page === "overview" ? (
            <>
              <StudyOverview ctx={ctx} studies={studies} />
              <Home ctx={ctx} tail={stream.tail} />
            </>
          ) : page === "studies" ? (
            <Studies ctx={ctx} studies={studies} />
          ) : page === "strategy" ? (
            <Strategy ctx={ctx} selected={job} />
          ) : page === "jobs" ? (
            <JobsPage ctx={ctx} />
          ) : page === "safety" ? (
            <Safety ctx={ctx} />
          ) : (
            <Research key={page} ctx={ctx} group={page} selected={job} />
          )}
        </div>
      </main>
      {newJob && <NewJob ctx={ctx} close={() => create(false)} />}
      {view && <Detail id={view} ctx={ctx} close={() => open(undefined)} />}
    </>
  )
}
createRoot(document.getElementById("root")!).render(<Console />)
