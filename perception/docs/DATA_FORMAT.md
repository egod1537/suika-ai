# 데이터 및 어댑터 계약

## 캡처 경계

학습 provider의 `episodes(count, frames_per_episode)`는 episode별 `Snapshot` 스트림을 반환한다. `SimulatorAdapter.capture()`는 정지한 tick에서 `capture_observation(width, height, include_labels=True)`를 호출하고 전후 `state_hash()`를 비교한다. P1 provider가 reset·rollout·tick callback을 소유한다. 렌더링 주기와 투하 의사결정 주기는 독립적이다.

| 필드 | 의미 |
|---|---|
| rgb | row-major 연속 uint8 [H,W,3], RGB. 독립 profile의 기본 viewport 576×800. |
| tick, label_tick, timestamp | RGB와 정답의 tick 일치 필수. 시뮬레이션 시간은 tick/hz 초. 관측 스트림은 실제 capture timestamp를 사용한다. |
| 객체 | entity_id, type_id, x/y(m), radius(m), vx/vy(m/s), angle(rad), omega(rad/s), visible_fraction, 선택적 has_contacted. |
| UI | 공개된 current_type, next_type, drop_x(보드 폭 비율), score, gameplay_state. 학습 프레임의 cooldown_ticks 및 danger_timer_ticks는 별도 메타데이터다. |
| 메타 | episode_id, seed, profile_id, config_hash, renderer_version, image_to_world(2×3 affine), 선택적 provenance. profile에는 K, S, 명시적 type_ids, 좌표·ROI·시간 보정값이 들어간다. |

좌상단 기준 픽셀 `(u,v)`와 좌하단 기준 월드 `(x,y)` 사이에서 보드 위·아래의 y 부호가 바뀐다. `Geometry`는 정수 반올림 후 실제 resize 폭·높이와 letterbox offset을 유지한다. radius_normalized는 월드 반지름/보드 폭이다. 외부 캡처용 좌표·클래스 대응은 독립적으로 측정한다. `remap_observation`은 명시적 타입 대응과 일치하는 월드 보정을 요구하며, profile 간 타이머 전이는 해제한다.

## 저장과 분할

- `manifest.json`에 schema, 데이터 소스, profile, 기본 tick offsets, 프레임·window 수 및 SHA-256이 있다. `episodes.jsonl`의 frame 순서와 shard별 frame 수로 각 window의 네 참조를 결정한다.
- `shards/*.npz`는 uint8 원본 RGB 묶음과 프레임별 ragged 정답 JSON 문자열을 담는다. 기본 8프레임 단위로 저장한다. episode를 넘는 window는 만들지 않는다. 최근 shard 두 개만 메모리에 보관하고 캐시에 올리기 전에 체크섬을 검사한다.
- 생성 중 임시 디렉터리에서 shard를 원자적으로 교체하고, 완료된 manifest와 함께 대상 경로로 rename한다. 오류가 생기면 해당 staging만 정리한다.
- `splits/{train,val,test}.json`은 episode ID 목록이다. 같은 seed, episode ID, branch_root, replay 또는 session을 연결 성분 단위로 묶는다. 그룹 수 기준 80/10/10에 근접하게 나누므로 작은 표본에서는 window 비율이 달라질 수 있다. 외부 관측 provider는 녹화 session을, 분기·재렌더 provider는 공통 root/replay를 기록해야 한다.
- 학습 전용 증강은 window에 동일한 좌우 반전, ROI 내 등방 스케일·이동, 색·밝기·대비·감마, 선택적 blur/JPEG를 적용한다. 반전 시 x/vx/angle/omega와 공개 drop x를 변환한다. 공간 축소 시 위치·반지름·선속도를 함께 변환한다. Mock renderer는 자체 도형·배경·경계선과 가림을 만들고 그리기 순서에서 보이는 픽셀 비율을 계산한다.
- 물리 렌더러 연결 후 첫 1,000 window에서 무변경 상태 해시, GT 원/중심 overlay, 속도 방향, 실제 인코딩 크기 및 학습 I/O를 점검한다. 10k, 100k는 후속 검토 규모다.

## 화면 추론에서 정책으로

`PublicView`에는 현재까지 공개된 픽셀·timestamp·session·profile, 선택적으로 확인된 마지막 투하 시각, 가시적인 위험 표시, overlay/loading 신호만 전달한다. predictor는 내부 GameState나 캡처 정답을 받지 않는다. 누락된 이력은 0 패딩과 temporal_valid_mask로 구분한다.

center는 x/W, y/H이고 velocity_xy는 m/s, omega는 rad/s이다. 정책 배열에서는 vx/10, vy/10, omega/10을 사용한다. 객체는 track ID 순서로 정렬한다. 표시는 null/unknown을 지원하며 정책 텐서의 0 패딩에는 별도 mask가 붙는다. 배열 한도를 넘기면 overflow=true 및 policy_ready=false가 된다.

정책 global 배열은 current one-hot(S), next one-hot(S), 정규화 drop x, 관측 가능한 can_drop, 추정 cooldown(초) 순서다. 남은 tick 수, 첫 접촉 여부, 생성 위치의 합법성 등 화면 근거가 없는 필드는 생성하지 않는다. cooldown만으로 can_drop을 추론하지 않는다. danger timer는 공개 표시의 연속 관측 길이로 계산하며, 표시가 없으면 unknown이다. 점수와 진행 상태는 global 메타에 남는다.

연결 대상은 결정 14의 5+K 스키마다. 현재 C++ 기본 정책 배열은 4+K이므로 두 배열의 메모리를 직접 호환하는 호출은 P1 계약 조율이 필요하다.
