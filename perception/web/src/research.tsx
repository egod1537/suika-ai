import { useState } from "react"
import { ArrowUpRight, ChevronRight } from "lucide-react"
import { busy, bytes, date, duration, fmt, short, useRead, values } from "./api"
import type { Context, Group, History, Job, Jobs, Sample, Values } from "./api"
import {
  ArtifactList,
  Badge,
  Chart,
  Empty,
  Facts,
  KPIs,
  Panel,
  Progress,
  Table,
  formatField,
} from "./ui"
import { SearchReplay } from "./replay"
import { Vision } from "./vision"

type DetailProps = { ctx: Context; j: Job; list: Job[]; events: Sample[] }
export function Research({
  ctx,
  group,
  selected,
}: {
  ctx: Context
  group: Group
  selected?: string
}) {
  const [q, filter] = useState("")
  const { data, error } = useRead<Jobs>(
    "jobs?group=" + group + "&limit=100&q=" + q,
    20000,
    ctx.revision,
  )
  const list = data?.items ?? []
  const fallback =
    group === "planning"
      ? list.find((j) => j.request.config_id.endsWith("-mcts") && j.state === "succeeded")
      : undefined
  const id =
    selected ??
    list.find(busy)?.job_id ??
    fallback?.job_id ??
    list.find((j) => j.state === "succeeded")?.job_id ??
    list[0]?.job_id
  const details = useRead<Job>(id && "jobs/" + id, 6500, ctx.revision)
  const j = details.data
  const all = j && !list.some((r) => r.job_id === id) ? [j, ...list] : list
  const { data: h } = useRead<History>(
    id && "runs/" + id + "/metrics?kind=metric&limit=500",
    busy(j) ? 5000 : 0,
    ctx.revision,
  )
  const events = h?.events ?? []
  const recipe = ctx.profiles.configs.find((r) => r.config_id === j?.request.config_id)
  const issue = error ?? details.error
  return (
    <>
      <div className="toolbar">
        <input
          className="runquery"
          placeholder="설정 검색"
          aria-label="설정 검색"
          value={q}
          maxLength={64}
          onChange={(e) => filter(e.target.value.replace(/[^a-zA-Z0-9_-]/g, ""))}
        />
        <select
          aria-label="실험 선택"
          className="flex"
          value={id ?? ""}
          onChange={(e) => ctx.go(group, e.target.value)}
        >
          {all.map((r) => (
            <option key={r.job_id} value={r.job_id}>
              {r.request.config_id}　·　{r.request.seed}　·　{short(r.job_id)}　·　
              {date(r.request.created_at_utc)}
            </option>
          ))}
        </select>
        <button disabled={!id} onClick={() => id && ctx.open(id)}>
          작업 상세 <ChevronRight />
        </button>
      </div>
      {issue && <div className="notice warn">{issue}</div>}
      {j ? (
        <div className="stack" key={j.job_id}>
          <div className="identity row wrap">
            <Badge state={j.state} />
            <strong>{j.request.config_id}</strong>
            <code>{j.stage}</code>
            <span>{j.request.profile_id}</span>
            <span>시드 {j.request.seed}</span>
            <code title={j.request.git_commit}>git {short(j.request.git_commit)}</code>
            <span className="push">{duration(j.elapsed ?? values(j.latest).elapsed)}</span>
          </div>
          {busy(j) && (
            <Panel>
              <Progress job={j} />
            </Panel>
          )}
          {j.reason_code && <p className="notice warn">{j.reason_code}</p>}
          {group === "vision" ? (
            <Vision {...{ j, recipe, events }} />
          ) : group === "policy" ? (
            <Policy {...{ j, ctx, list, events }} />
          ) : group === "bench" ? (
            <Profiling {...{ ctx, j, list, events }} />
          ) : (
            <>
              {j.request.config_id.endsWith("-mcts") || j.request.job_type !== "mcts_benchmark" ? (
                <SearchReplay j={j} />
              ) : null}
              <Scores ctx={ctx} list={list} group="planning" />
            </>
          )}
          <Panel title="실험 결과" action={<code>{short(j.job_id)}</code>}>
            <Facts record={j.result ?? values(j.latest)} />
          </Panel>
          <details className="panel">
            <summary>실행 설정과 산출물 · {j.artifacts?.length ?? 0}</summary>
            <Facts
              record={{
                ...recipe?.options,
                ...j.request.limits,
                model_id: j.request.checkpoint_id,
                dataset_id: j.request.dataset_id,
                hash: j.request.dataset_hash,
              }}
            />
            <ArtifactList items={j.artifacts} />
          </details>
        </div>
      ) : (
        <Panel>
          <Empty>
            {issue ?? (data && !id ? "조건에 맞는 실험이 없습니다." : "실험 불러오는 중")}
          </Empty>
        </Panel>
      )}
    </>
  )
}

function Scores({ ctx, list, group }: { ctx: Context; list: Job[]; group: Group }) {
  const ids = list.filter((v) => v.result?.score_mean != null)
  return (
    <Panel title="점수 및 지연 비교" action={<span className="muted">{ids.length}개 결과</span>}>
      {ids.length ? (
        <>
          <p className="hint">
            표본 수와 관측 조건을 함께 확인하세요. 동일한 게임 시드 비교는 대응 표본 평가에서 확인할
            수 있습니다.
          </p>
          <Table
            headers={[
              "설정 / 실행",
              "관측 / 평가군",
              "게임",
              "평균",
              "중앙값",
              "p10 – p90",
              "실패 / 잘림",
              "p95 (ms)",
              "탐색 횟수",
              "실행 시간",
            ]}
          >
            {ids.slice(0, 40).map((v) => {
              const m = v.result!
              return (
                <tr key={v.job_id}>
                  <td>
                    <button className="link" onClick={() => ctx.go(group, v.job_id)}>
                      {v.request.config_id}
                    </button>
                    <small>
                      {short(v.job_id)} · {v.request.seed} · {short(v.request.checkpoint_id)}
                    </small>
                  </td>
                  <td>
                    {fmt(m.observation ?? m.mask)}
                    <small>{fmt(m.suite ?? m.split)}</small>
                  </td>
                  <td>{fmt(m.episodes ?? m.total_episodes)}</td>
                  <td>
                    <b>{fmt(m.score_mean, 1)}</b>
                  </td>
                  <td>{fmt(m.score_median)}</td>
                  <td>
                    {fmt(m.score_p10)} – {fmt(m.score_p90)}
                  </td>
                  <td>
                    {fmt(m.errors)} / {fmt(m.truncated)}
                  </td>
                  <td>{fmt(m.decision_p95_ms, 3)}</td>
                  <td>{fmt(m.simulations ?? m.mcts_calls)}</td>
                  <td>{duration(v.elapsed)}</td>
                </tr>
              )
            })}
          </Table>
        </>
      ) : (
        <Empty>비교 가능한 평가가 없습니다.</Empty>
      )}
    </Panel>
  )
}
function EndToEnd({ j }: { j: Job }) {
  const ref = j.artifacts?.find((v) => v.kind === "evaluation")
  const { data } = useRead<{
    timing_ms: Record<string, Values>
    paired_rgb_minus_gt: { ci95?: number[]; pairs: number; mean_delta: number }
    rejections: Values
  }>(ref && "artifacts/" + ref.id)
  if (!data?.timing_ms) return null
  const diff = data.paired_rgb_minus_gt
  return (
    <Panel title="단계별 지연 · ms" action={<span className="muted">워밍업 제외</span>}>
      <p className="hint">
        RGB − GT　{diff.pairs}쌍 · 평균 {fmt(diff.mean_delta)}점 · 95% 신뢰구간{" "}
        {diff.ci95?.map((x) => fmt(x, 1)).join(" ~ ") ?? "—"}
      </p>
      <Table headers={["구간", "p50", "p95", "p99"]}>
        {Object.entries(data.timing_ms).map(([k, v]) => (
          <tr key={k}>
            <td>{k}</td>
            <td>{fmt(v.p50, 3)}</td>
            <td>{fmt(v.p95, 3)}</td>
            <td>{fmt(v.p99, 3)}</td>
          </tr>
        ))}
      </Table>
      {Object.keys(data.rejections).length > 0 && <Facts record={data.rejections} />}
    </Panel>
  )
}

function Policy({ ctx, j, list, events }: DetailProps) {
  const m = { ...values(j.latest), ...values(events.at(-1)), ...j.result }
  const active = busy(j)
  const actor = j.artifacts?.find((a) => a.kind === "actor")
  return (
    <>
      <Panel
        title={String(m.algorithm ?? j.request.job_type)}
        action={
          <code title={actor?.id ?? j.request.checkpoint_id}>
            모델 {short(actor?.id ?? j.request.checkpoint_id)}
          </code>
        }
      >
        <KPIs
          rows={[
            ["결정", fmt(m.decisions ?? (active ? j.progress.done : undefined))],
            ["게임", fmt(m.total_episodes ?? m.episodes)],
            ["평균 점수", fmt(m.score_mean, 1)],
            ["중앙값", fmt(m.score_median, 1)],
          ]}
        />
        <Facts
          record={m}
          keys={[
            "policy_version",
            "raw_reward",
            "actor_loss",
            "critic_loss",
            "entropy",
            "kl",
            "clip_fraction",
            "explained_variance",
            "lr",
            "samples_s",
            "physics_ticks_s",
            "update_samples_s",
            "mcts_calls",
            "illegal",
            "decision_p95_ms",
            "val_score",
          ]}
        />
      </Panel>
      {events.length > 0 && (
        <div className="two">
          {(
            [
              ["게임 점수", ["score_mean", "score_median", "val_score"]],
              ["정책 및 가치 손실", ["actor_loss", "critic_loss", "train_policy", "train_value"]],
              ["KL 및 클리핑 비율", ["kl", "clip_fraction", "explained_variance"]],
              ["엔트로피", ["entropy", "val_entropy"]],
              ["수집 및 갱신 처리량", ["samples_s", "update_samples_s"]],
              ["학습 구간별 시간 · s", ["collect_s", "learner_s"]],
            ] as [string, string[]][]
          )
            .filter(([, keys]) => events.some((e) => keys.some((k) => e.metrics[k]?.available)))
            .map(([title, lines]) => (
              <Panel key={title}>
                <Chart {...{ title, lines, events }} axis="epoch" />
              </Panel>
            ))}
        </div>
      )}
      {j.request.job_type === "policy_closed_loop_eval" && (
        <>
          <Panel title="RGB 폐루프">
            <Facts
              record={m}
              keys={[
                "gt_score",
                "score_mean",
                "score_drop",
                "no_action_rate",
                "terminal_accuracy",
                "illegal",
                "confidence",
                "mcts_calls",
                "decision_p95_ms",
              ]}
            />
          </Panel>
          <EndToEnd j={j} />
        </>
      )}
      {j.request.job_type === "expert_iteration" && (
        <Panel title="후보 승격 판단">
          <Facts record={m} />
        </Panel>
      )}
      <Scores list={list} group="policy" ctx={ctx} />
    </>
  )
}
function tableValues(j: Job): Values {
  const r = j.request
  return {
    config_id: r.config_id,
    job_type: r.job_type,
    commit: r.git_commit,
    config_hash: r.config_hash,
    profile_id: r.profile_id,
    dataset_hash: r.dataset_hash,
    checkpoint: r.checkpoint_id,
    seed: r.seed,
    workers: r.resources.cpu_workers,
    threads: r.resources.cpu_threads_per_worker,
    gpu_slots: r.resources.gpu_slots,
    ...r.limits,
    wall_seconds: j.elapsed,
    ...j.result,
  }
}
function Diff({ left, list }: { left: Job; list: Job[] }) {
  const others = list.filter((j) => j.job_id !== left.job_id)
  const [id, pick] = useState("")
  const right = others.find((j) => j.job_id === id) ?? others[0]
  if (!right) return null
  const a = tableValues(left),
    b = tableValues(right)
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])].filter((k) => a[k] !== b[k])
  const comparable = [
    "job_type",
    "profile_id",
    "dataset_hash",
    "suite",
    "episodes",
    "seed",
    "budget",
    "observation",
  ].every((k) => a[k] === b[k])
  return (
    <Panel
      title="실행 차이"
      action={
        <select aria-label="비교 실행" value={right.job_id} onChange={(e) => pick(e.target.value)}>
          {others.map((j) => (
            <option key={j.job_id} value={j.job_id}>
              {j.request.config_id} · {short(j.job_id)}
            </option>
          ))}
        </select>
      }
    >
      {!comparable && (
        <p className="hint off">
          평가 조건이 다릅니다. 수치 차이를 성능 개선으로 해석하기 어렵습니다.
        </p>
      )}
      <Table headers={["항목", short(left.job_id), short(right.job_id)]}>
        {keys.map((k) => (
          <tr key={k}>
            <td>{k}</td>
            {[a, b].map((m, i) => (
              <td key={i}>
                <code className="break">{formatField(k, m[k])}</code>
              </td>
            ))}
          </tr>
        ))}
      </Table>
    </Panel>
  )
}
function Profiling({ ctx, j, events, list }: DetailProps) {
  const profile = j.artifacts?.find((a) => a.kind === "profile")
  const { data: trace } = useRead<{ functions: Values[]; phases: Values[] }>(
    profile && "artifacts/" + profile.id,
  )
  const history = useRead<History>(
    "runs/" + j.job_id + "/metrics?kind=progress&limit=340",
    busy(j) ? 7000 : 0,
  )
  const samples = history.data?.events ?? []
  const host = samples.map((e) => ({
    ...e,
    metrics: Object.fromEntries(
      Object.entries(e.metrics).map(([k, m]) => [
        k,
        {
          ...m,
          value: typeof m.value === "number" && m.unit === "bytes" ? m.value / 2 ** 20 : m.value,
        },
      ]),
    ),
  }))
  const perf = list.filter((v) => v.result).slice(0, 36)
  const phases = samples.reduce(
    (out, e, i) => {
      const v = out.at(-1)
      if (v?.name === e.stage) v.n++
      else out.push({ name: e.stage, n: 1, from: e.timestamp_utc, index: i })
      return out
    },
    [] as { name: string; n: number; from: string; index: number }[],
  )
  return (
    <>
      <Panel
        title="프로세스 진행 구간"
        action={<span className="muted">{samples.length} 표본</span>}
      >
        {samples.length ? (
          <>
            <div className="phases">
              {phases.map((p) => (
                <i key={p.index} title={date(p.from) + " · " + p.name} style={{ flex: p.n }} />
              ))}
            </div>
            <p className="hint">{[...new Set(phases.map((p) => p.name))].join("　/　")}</p>
          </>
        ) : (
          <Empty />
        )}
      </Panel>
      <div className="two">
        <Panel>
          <Chart title="프로세스 CPU · 1코어 기준 %" events={host} lines={["cpu_one_core"]} />
        </Panel>
        <Panel>
          <Chart
            title="메모리 · MiB"
            events={host}
            lines={["rss_tree", "driver_allocated_memory", "current_allocated_memory"]}
          />
        </Panel>
        <Panel>
          <Chart
            title="워커 처리량 · 초당"
            events={samples}
            lines={["samples_s", "physics_ticks_s", "nodes_s", "windows_s"]}
          />
        </Panel>
        <Panel>
          <Chart title="스왑 변화 · MiB" events={host} lines={["swap_delta"]} />
        </Panel>
        {events.length > 0 && (
          <Panel>
            <Chart
              title="배치 시간"
              events={events}
              lines={["learner_s", "collect_s", "validation_s", "timing_train_s"]}
            />
          </Panel>
        )}
      </div>
      <Panel title="작업별 처리량">
        <Table
          headers={[
            "실험",
            "워커 × 스레드",
            "배치",
            "샘플/s",
            "틱/s",
            "노드/s",
            "RSS 예산",
            "시간",
          ]}
        >
          {perf.map((v) => {
            const r = v.request,
              m = v.result!,
              opt = ctx.profiles.configs.find((a) => a.config_id === r.config_id)?.options
            return (
              <tr key={v.job_id}>
                <td>
                  <button className="link" onClick={() => ctx.go("bench", v.job_id)}>
                    {r.config_id}
                    <ArrowUpRight />
                  </button>
                  <small>{short(v.job_id)}</small>
                </td>
                <td>
                  {r.resources.cpu_workers} × {r.resources.cpu_threads_per_worker}
                </td>
                <td>{fmt(m.batch ?? opt?.batch)}</td>
                <td>{fmt(m.samples_s ?? m.windows_s ?? m.decisions_s)}</td>
                <td>{fmt(m.physics_ticks_s, 1)}</td>
                <td>{fmt(m.nodes_s, 1)}</td>
                <td>{bytes(r.resources.estimated_rss_bytes)}</td>
                <td>{duration(v.elapsed)}</td>
              </tr>
            )
          })}
        </Table>
      </Panel>
      {trace && (
        <Panel
          title="수집한 프로파일"
          action={<span className="muted">cProfile · 상위 누적 시간</span>}
        >
          <Table headers={["함수", "소스", "호출", "자체 시간 (ms)", "누적 (ms)"]}>
            {trace.functions.slice(0, 16).map((fn, i) => (
              <tr key={i}>
                <td>{fmt(fn.function)}</td>
                <td>
                  {fmt(fn.source)} · {fmt(fn.line)}
                </td>
                <td>{fmt(fn.calls)}</td>
                <td>{fmt(fn.self_ms)}</td>
                <td>{fmt(fn.inclusive_ms)}</td>
              </tr>
            ))}
          </Table>
          <Table headers={["구간", "시작 (s)", "시간 (s)", "틱/s"]}>
            {trace.phases.map((p, i) => (
              <tr key={i}>
                <td>{fmt(p.phase)}</td>
                <td>{fmt(p.at)}</td>
                <td>{fmt(p.seconds)}</td>
                <td>{fmt(p.ticks_s, 1)}</td>
              </tr>
            ))}
          </Table>
        </Panel>
      )}
      <Diff left={j} list={list} />
    </>
  )
}
