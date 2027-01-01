import { useEffect, useState } from "react"
import {
  ArrowRight,
  Check,
  ChevronRight,
  Clock3,
  Pause,
  Play,
  Plus,
  RotateCw,
  Search,
  Square,
} from "lucide-react"
import type { Artifact, Context, Job, Jobs, Page, Recipe, Selection, State } from "./api"
import {
  busy,
  bytes,
  date,
  duration,
  fmt,
  label,
  mutate,
  short,
  titles,
  useRead,
  values,
} from "./api"
import {
  ArtifactList,
  Badge,
  Empty,
  Facts,
  JobTable,
  Modal,
  Pager,
  Panel,
  Progress,
  Table,
} from "./ui"

export function JobsPage({ ctx }: { ctx: Context }) {
  const [filter, state] = useState("")
  const [offset, page] = useState(0)
  const [q, search] = useState("")
  const path = "jobs?limit=40&cursor=" + offset + (filter ? "&state=" + filter : "") + "&q=" + q
  const jobs = useRead<Jobs>(path, 12000, ctx.revision)
  return (
    <>
      <div className="toolbar">
        <label className="search">
          <Search />
          <input
            aria-label="작업 찾기"
            placeholder="작업 ID 또는 설정 검색"
            value={q}
            maxLength={64}
            onChange={(e) => {
              search(e.target.value.replace(/[^a-zA-Z0-9_-]/g, ""))
              page(0)
            }}
          />
        </label>
        <select
          aria-label="상태 필터"
          value={filter}
          onChange={(e) => {
            state(e.target.value)
            page(0)
          }}
        >
          <option value="">모든 상태</option>
          {Object.entries(label).map(([k, v]) => (
            <option key={k} value={k}>
              {v} ({ctx.home.counts[k as State] ?? 0})
            </option>
          ))}
        </select>
        <button className="primary push" onClick={ctx.create}>
          <Plus />새 작업
        </button>
      </div>
      <Panel
        title="실행 기록"
        action={<Pager offset={offset} set={page} next={jobs.data?.next_cursor} />}
      >
        {jobs.data ? (
          <JobTable jobs={jobs.data.items} open={ctx.open} />
        ) : (
          <Empty>{jobs.error ?? "목록 불러오는 중"}</Empty>
        )}
      </Panel>
    </>
  )
}
function Budget({ ctx, recipe: r }: { ctx: Context; recipe: Recipe }) {
  const cap = ctx.profiles.caps
  const v = r.resources
  return (
    <Table headers={["할당 항목", "요청", "안전 상한"]}>
      <tr>
        <td>CPU 워커 × 스레드</td>
        <td>
          {v.cpu_workers} × {v.cpu_threads_per_worker}
        </td>
        <td>{cap.cpu}</td>
      </tr>
      <tr>
        <td>MPS 슬롯</td>
        <td>{v.gpu_slots}</td>
        <td>{cap.gpu}</td>
      </tr>
      <tr>
        <td>프로세스 트리 RSS</td>
        <td>{bytes(v.estimated_rss_bytes)}</td>
        <td>{bytes(cap.tree)}</td>
      </tr>
      <tr>
        <td>MPS 드라이버</td>
        <td>{bytes(v.estimated_driver_bytes)}</td>
        <td>{bytes(cap.driver)}</td>
      </tr>
      <tr>
        <td>디스크 예상량</td>
        <td>{bytes(v.estimated_disk_bytes)}</td>
        <td>가용 {bytes(cap.disk_reserve)} 유지</td>
      </tr>
      <tr>
        <td>실행 시간</td>
        <td>{duration(r.limits.max_wall_seconds)}</td>
        <td>{duration(cap.wall_seconds)}</td>
      </tr>
    </Table>
  )
}
type Props = { ctx: Context; close: () => void }
type Outcome = { job_id: string; state: State }
export function NewJob({ ctx, close }: Props) {
  const { configs } = ctx.profiles
  const [type, setType] = useState<Recipe["job_type"]>("rl_train")
  const [id, pick] = useState("ppo-cpu-smoke")
  const recipe = configs.find((r) => r.config_id === id) ?? configs[0]
  const choices = configs.filter((r) => r.job_type === type)
  const { data: artifacts, error } = useRead<Artifact[]>("catalog")
  const mode = recipe.options.comparison
  const recent = useRead<Jobs>(mode ? "jobs?group=policy&limit=100" : "jobs?limit=80")
  const eligible = (j: Job) => {
    if (!mode) return busy(j) || j.state === "succeeded"
    if (j.state !== "succeeded" || j.result?.episodes !== 100 || j.request.seed !== 28131)
      return false
    if (mode === "policy") return j.request.config_id === "actor-promotion-observable"
    if (j.result?.suite && j.result.suite !== "validation") return false
    if (mode === "search")
      return j.request.config_id === "validate-mcts" || j.request.job_type === "expert_iteration"
    return j.result?.score_mean != null
  }
  const [sending, wait] = useState(false)
  const [problem, fail] = useState("")
  const [key, newKey] = useState(() => crypto.randomUUID())
  const blocked = ctx.health.stop_latched || ctx.home.stale || !ctx.health.connected
  return (
    <Modal title="새 작업" close={close}>
      <form
        className="stack"
        key={key}
        onChange={() => fail("")}
        onSubmit={async (e) => {
          e.preventDefault()
          if (sending || blocked) return
          const data = new FormData(e.currentTarget)
          const dependencies = data.getAll("dependencies").map(String)
          if (dependencies.length > 8 || (mode && dependencies.length < 2)) {
            fail(mode ? "비교할 100게임 실행을 2~8개 선택하세요." : "선행 작업은 최대 8개입니다.")
            return
          }
          const body: Selection = {
            config_id: recipe.config_id,
            job_type: recipe.job_type,
            seed: Number(data.get("seed")),
            idempotency_key: key,
            depends_on: dependencies,
            dataset_id: String(data.get("dataset") ?? "") || null,
            checkpoint_id: String(data.get("checkpoint") ?? "") || null,
            limits: { ...recipe.limits, max_wall_seconds: Number(data.get("wall")) },
          }
          wait(true)
          try {
            const result = await mutate<Outcome>("jobs", ctx.health.csrf, key, body)
            ctx.refresh()
            close()
            ctx.open(result.job_id)
          } catch (e) {
            fail(String(e))
          } finally {
            wait(false)
          }
        }}
      >
        <div className="formgrid">
          <label>
            작업 유형
            <select
              value={type}
              onChange={(e) => {
                const t = e.target.value as Recipe["job_type"]
                setType(t)
                pick(configs.find((r) => r.job_type === t)!.config_id)
                newKey(crypto.randomUUID())
              }}
            >
              {[...new Set(configs.map((c) => c.job_type))].sort().map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
          <label>
            설정 프로필
            <select
              value={recipe.config_id}
              onChange={(e) => {
                pick(e.target.value)
                newKey(crypto.randomUUID())
              }}
            >
              {choices.map((x) => (
                <option key={x.config_id}>{x.config_id}</option>
              ))}
            </select>
          </label>
          <label>
            시드
            <input
              type="number"
              name="seed"
              min={0}
              max={2147483647}
              required
              defaultValue={recipe.seed}
            />
          </label>
          <label>
            최대 실행 시간 (초)
            <input
              type="number"
              name="wall"
              min={1}
              max={recipe.limits.max_wall_seconds}
              required
              defaultValue={recipe.limits.max_wall_seconds}
            />
          </label>
          {Object.entries(recipe.inputs).map(([field, kind]) => (
            <label key={field}>
              {kind}
              <select required defaultValue="" name={field}>
                <option value="">산출물 선택</option>
                {artifacts
                  ?.filter((a) => a.kind === kind)
                  .map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.config_id} · {a.seed} · {short(a.id)}
                    </option>
                  ))}
              </select>
            </label>
          ))}
        </div>
        <details open={!!mode}>
          <summary>{mode ? "대응 평가 지정 · 2~8개" : "선행 작업 지정 · 최대 8개"}</summary>
          {mode && (
            <p className="hint">
              {mode === "policy"
                ? "별도 선정군에서 평가한 정책을 선택하세요."
                : mode === "search"
                  ? "기준 validate-mcts와 신경망 탐색을 선택하세요."
                  : "동일한 검증군에서 평가한 결과를 선택하세요. 표에서 가장 위에 있는 선택 항목이 기준입니다."}
            </p>
          )}
          {mode && recent.data && !recent.data.items.some(eligible) && (
            <p className="hint">조건을 만족하는 최근 평가가 없습니다.</p>
          )}
          {recent.error && <p className="notice warn">{recent.error}</p>}
          <div className="choices">
            {recent.data?.items.filter(eligible).map((j) => (
              <label key={j.job_id}>
                <input type="checkbox" name="dependencies" value={j.job_id} />
                {j.request.config_id} · {short(j.job_id)} ·{" "}
                {mode ? fmt(j.result?.score_mean) + "점" : label[j.state]}
              </label>
            ))}
          </div>
        </details>
        <section>
          <h3>
            {recipe.profile_id} · {recipe.resumable ? "체크포인트 지원" : "일시정지 미지원"}
          </h3>
          <Budget ctx={ctx} recipe={recipe} />
        </section>
        <details>
          <summary>실행 설정 및 제한</summary>
          <Facts record={{ ...recipe.options, ...recipe.limits }} />
        </details>
        {(problem || error || blocked) && (
          <div className="notice warn">
            {problem || error || "안전 상태를 확인할 때까지 작업 제출이 제한됩니다."}
          </div>
        )}
        <div className="row end">
          <button type="button" onClick={close}>
            취소
          </button>
          <button type="submit" className="primary" disabled={sending || blocked}>
            <Check />
            {sending ? "제출 중" : "대기열에 추가"}
          </button>
        </div>
      </form>
    </Modal>
  )
}

function LogTail({ job }: { job: Job }) {
  const [cursor, set] = useState<number>()
  const { data, error } = useRead<{ cursor: number; lines: string[] }>(
    "jobs/" + job.job_id + "/logs?limit=80" + (cursor === undefined ? "" : "&cursor=" + cursor),
    cursor === undefined && busy(job) ? 4200 : 0,
  )
  return (
    <>
      <div className="row wrap">
        <button onClick={() => set(0)}>처음부터</button>
        <button
          disabled={cursor === undefined || !data || data.cursor >= job.log_cursor}
          onClick={() => set(data?.cursor)}
        >
          다음 <ChevronRight />
        </button>
        <button onClick={() => set(undefined)}>최신</button>
        <small>
          {fmt(data?.cursor)} / {fmt(job.log_cursor)} B
        </small>
      </div>
      <pre>{error ?? (data?.lines.length ? data.lines.join("\n") : "표시할 로그가 없습니다.")}</pre>
    </>
  )
}
function pageFor(j: Job): Page {
  const kind = j.request.job_type
  return kind.startsWith("perception")
    ? "vision"
    : kind.startsWith("mcts")
      ? "planning"
      : ["build", "test", "profile_capture"].includes(kind)
        ? "bench"
        : "policy"
}
const commands = {
  pause: ["일시정지", "저장 가능한 경계에서 체크포인트를 기록하고 자원을 반환합니다.", Pause],
  stop: ["중단", "이 작업을 중단합니다. 마지막 저장 이후의 진행분을 잃을 수 있습니다.", Square],
  resume: ["계속", "저장한 체크포인트에서 실행을 재개합니다.", Play],
  retry: ["재시도", "안전 점검과 복구 조건을 다시 확인하고 대기열에 등록합니다.", RotateCw],
} as const
type Command = keyof typeof commands
export function Detail({ ctx, close, id }: { id: string } & Props) {
  const { data: j, error, refresh } = useRead<Job>("jobs/" + id, 3200, ctx.revision)
  const [action, choose] = useState<Command>()
  const [key, setKey] = useState("")
  const [sending, wait] = useState(false)
  const [problem, fail] = useState("")
  const [tab, pick] = useState("기본 정보")
  useEffect(() => {
    pick("기본 정보")
    choose(undefined)
  }, [id])
  if (!j)
    return (
      <Modal title="작업 정보" close={close}>
        <Empty>{error ?? "불러오는 중"}</Empty>
      </Modal>
    )
  const r = j.request,
    p = pageFor(j)
  const actions: Command[] = []
  if (j.state === "running" && j.resumable) actions.push("pause")
  if (j.state === "paused" && j.checkpoint_id) actions.push("resume")
  if (["blocked", "stopped", "failed"].includes(j.state)) actions.push("retry")
  if (["queued", "preflight", "running", "paused", "pausing", "blocked"].includes(j.state))
    actions.push("stop")
  return (
    <Modal title={r.config_id} close={close}>
      <div className="row wrap">
        <Badge state={j.state} />
        <code>{id}</code>
        <button
          className="link push"
          onClick={() => {
            close()
            ctx.go(p, id)
          }}
        >
          {titles[p]} <ArrowRight />
        </button>
      </div>
      <Progress job={j} />
      {j.reason_code && <p className="notice warn">{j.reason_code}</p>}
      {actions.length > 0 && (
        <div className="row wrap">
          {actions.map((k) => {
            const [name, , Icon] = commands[k]
            return (
              <button
                key={k}
                className={k === "stop" ? "danger" : ""}
                onClick={() => {
                  choose(k)
                  setKey(crypto.randomUUID())
                  fail("")
                }}
              >
                <Icon />
                {name}
              </button>
            )
          })}
        </div>
      )}
      {action && (
        <Modal
          title={commands[action][0] + " 확인"}
          small
          close={() => !sending && choose(undefined)}
        >
          <p>
            <b>{r.config_id}</b>
          </p>
          <p>{commands[action][1]}</p>
          {problem && <p className="notice warn">{problem}</p>}
          <div className="row end">
            <button disabled={sending} onClick={() => choose(undefined)}>
              취소
            </button>
            <button
              className={action === "stop" ? "danger" : "primary"}
              disabled={sending}
              onClick={async () => {
                if (sending) return
                wait(true)
                try {
                  await mutate("jobs/" + id + "/" + action, ctx.health.csrf, key)
                  choose(undefined)
                  refresh()
                  ctx.refresh()
                } catch (e) {
                  fail(String(e))
                } finally {
                  wait(false)
                }
              }}
            >
              {commands[action][0]}
            </button>
          </div>
        </Modal>
      )}
      <div className="tabs">
        {["기본 정보", "측정값", "로그", "산출물", "안전 점검"].map((t) => (
          <button key={t} aria-pressed={t === tab} onClick={() => pick(t)}>
            {t}
          </button>
        ))}
      </div>
      {error && <p className="notice warn">{error}</p>}
      {tab === "기본 정보" && (
        <>
          <Facts
            record={{
              job_type: r.job_type,
              profile: r.profile_id,
              seed: r.seed,
              registered: date(r.created_at_utc),
              heartbeat: date(j.last_heartbeat_utc),
              attempts: j.attempts,
              git: r.git_commit,
              config: r.config_hash,
              dataset: r.dataset_hash,
              model: r.checkpoint_id,
              resume: j.checkpoint_id,
              dependencies: r.depends_on?.join(", "),
            }}
          />
          <h3>
            <Clock3 />
            상태 전환
          </h3>
          <Table headers={["시각", "이전", "이후", "사유"]}>
            {j.transitions?.map((e) => {
              const m = values(e)
              return (
                <tr key={e.event_id}>
                  <td>{date(e.timestamp_utc)}</td>
                  <td>{fmt(m.previous_state)}</td>
                  <td>{fmt(m.state)}</td>
                  <td>{fmt(m.reason)}</td>
                </tr>
              )
            })}
          </Table>
        </>
      )}
      {tab === "측정값" && (
        <>
          <h3>{j.result ? "실행 결과" : "최근 진행 정보"}</h3>
          <Facts record={j.result ?? values(j.latest)} />
        </>
      )}
      {tab === "로그" && <LogTail job={j} />}
      {tab === "산출물" && <ArtifactList items={j.artifacts} />}
      {tab === "안전 점검" && (
        <>
          <Budget ctx={ctx} recipe={r} />
          <h3>사전 점검 · {j.preflight ? (j.preflight.reason ?? "통과") : "대기"}</h3>
          <Facts record={j.preflight?.sample} />
          <h3>감시 결과</h3>
          <Facts record={j.guard ?? values(j.latest)} />
        </>
      )}
    </Modal>
  )
}
