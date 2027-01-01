import type { State } from "./api"

export type Measurements = Record<string, number | undefined>
export type Run = {
  id: string
  seed: number
  config: string
  state: State
  git: string
  created: string
  stage: string
  reason?: string
  panel: string
  replicate?: number
  verified?: boolean
  arm?: string
  phase?: number
  init?: string
  training_job?: string
  parent?: string
  n?: number
  mean?: number
  median?: number
  clears?: number
  p95?: number
  elapsed?: number
  wall_cap: number
  done?: number
  total?: number
  max_rss?: number
}
export type Listing = {
  items: Run[]
  next_cursor: number | null
  budget: Measurements
  decisions: number[]
  version: string
}
export type Point = {
  epoch: number
  gate: string
  time?: string
  milestone: boolean
  best: boolean
  [key: string]: number | boolean | string | undefined
}
export type Change = {
  status: string
  pre: number[]
  epoch: number
  interval: number[]
  slope?: number
  persistence?: number
  growth?: number
  signal?: string
  reason?: string
  through?: number
}
export type Game = {
  seed: string
  termination: string
  top: boolean
  number_removed: number
  drops: number
  score: number
  ticks: number
  first_high_stage_drop?: number
  first_clear_drop?: number
  second_clear_drop?: number
}
export type StageTable = {
  group: string
  config?: string
  games: number
  seeds: number
  max_mass: number
  max_live_mass: number
  censored: number
  birth_games: number
  two_top_events: number
  clear_games: number
  first_clear_live: number
  milestones: Record<string, Measurements>
  windows: {
    target: string
    horizon: number
    entries: number
    immediate: number
    reached: number
    reached_censored: number
    sustained: number
    sustained_censored: number
    alive: number
    alive_censored: number
  }[]
}
export type Study = {
  job: Run
  points: Point[]
  changes: Change[]
  games: Game[]
  sensitivity: Record<string, Measurements>
  stage_metrics?: StageTable[]
  gamma?: number
  optimizer_reset?: boolean
  critic_reset?: boolean
  predecessor?: string
  potential_scale?: number
  variant?: string
  schedule?: string
  rng?: string
  end_epoch?: number
  remaining?: Measurements
  replay?: boolean
  visual?: Measurements
  frames?: number
}
export const palette = ["var(--mint)", "var(--blue)", "var(--amber)", "var(--violet)"]
export const axes: Record<string, string> = {
  added_decisions: "추가 결정 수",
  total_decisions: "누적 결정 수",
  added_drops: "추가 투하 수",
  total_drops: "누적 투하 수",
  added_ticks: "추가 물리 틱",
  total_ticks: "누적 물리 틱",
  elapsed_s: "추가 시간 (초)",
  total_wall_s: "누적 시간 (초)",
}
export const outcomes: Record<string, string> = {
  mean: "평균 점수",
  median: "중앙값",
  p10: "P10",
  p90: "P90",
  first: "첫 제거율",
  top: "최고 단계 생성률",
  repeat: "반복 제거율",
  clear_per_1000: "제거 / 1,000회 투하",
  mean_drops: "평균 투하 수",
}
export const diagnostics: Record<string, string> = {
  entropy_normalized: "정규화 엔트로피",
  entropy: "엔트로피",
  clip_fraction: "클리핑 비율",
  kl: "근사 KL",
  explained_variance: "설명 분산",
  actor_loss: "정책 손실",
  critic_loss: "가치 손실",
  grad_norm: "기울기 노름",
  lr: "학습률",
  target_std: "목표값 표준편차",
  gae_std: "GAE 표준편차",
  samples_s: "결정 / 초",
  physics_ticks_s: "물리 틱 / 초",
  spatial_s: "공간 계산 (초)",
  latency_p95_ms: "추론 P95 (ms)",
  rss_bytes: "RSS (바이트)",
  mps_bytes: "MPS (바이트)",
}
export const stages: Record<string, string> = {
  val: "고정 검증",
  stage: "추가 검증",
  test: "최종 시험",
  confirmation: "독립 확인",
  sensor: "관측 교란",
  screen: "CNN 비교",
  baseline: "기존 정책",
  exact: "재개 검증",
  high: "최고 단계",
  stage_archive: "기존 기록 재생",
}
export const gates: Record<string, string> = {
  uncertain: "판정 보류",
  plateau: "정체 구간",
  changing: "추세 변화",
  gradual: "완만한 변화",
  candidate: "후보",
  rejected: "기각",
  needs_fresh: "독립 확인 필요",
  confirmed: "독립 확인됨",
  interrupted: "구간 중단",
  leading_signal: "상위권 신호",
  learning: "학습 중",
  emerging: "선행 신호",
  plateau_uncertain: "정체 판단 보류",
  breakthrough_candidate: "변곡점 후보",
  unstable: "불안정",
  stagnant: "정체",
  resource_blocked: "자원 제한",
}
export const nameOf = (job: Run) => job.config.replace(/^nm-/, "").toUpperCase() + " · " + job.seed
export const component: Record<string, string> = {
  corner: "C 모서리",
  pair: "P 접근 가능한 짝",
  ladder: "L 연쇄",
  open: "O 열린 공간",
  trap_avoid: "T 끼임 회피",
  safety: "H 위험선 여유",
}
export const fields = (set: Record<string, string>) => Object.keys(set)
export const scalar = (row: Point | undefined, key: string): number | undefined =>
  typeof row?.[key] === "number" ? (row[key] as number) : undefined
