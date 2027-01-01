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

## 공개 상태와 탐색 데이터 v1

Mac의 독립 기본 설정에서 `K=11`, `S=5`, `A=64`, 최대 객체 수 128이다. 각 결정에는 다음 값만 관측 채널에 들어간다.

| 배열 | 한 시점의 형태 | 의미 |
| --- | --- | --- |
| objects | 128 × 15 | x/보드 폭, y/높이, vx와 vy를 10 m/s로 나눈 값, 타입 one-hot |
| object_mask | 128 | 객체 행 존재 여부 |
| global | 13 | 현재와 다음 타입, 가로 위치, 투하 가능 여부, cooldown |
| action_mask | 64 | 합법 위치. 공개 평가에서는 화면의 투하 가능 여부를 64개 위치에 적용 |
| danger_timer | 스칼라 | 시뮬레이터에서만 알 수 있는 값. actor는 cooldown과 함께 마스킹 |

`pack()`에서 위치별 유효성, 객체 confidence와 global_valid를 별도로 만든다. GT와 CNN은 좌표 원점과 단위를 공유한다. 추정이 불가능한 속도는 유효성 비트를 끈다. 센서 오차 평가에서도 원본 배열은 변경하지 않는다.

`search-distributions-v1`은 성공한 작업의 `teacher.json`과 에피소드별 `shards/NNNNNN.npz`를 사용한다. 경로는 작업 디렉터리 내부에서만 해석한다. SHA-256, 파일 크기와 형태, 자료형, 유한성, 행동 마스크, 합법 확률 질량, 보상 합계와 경계를 읽을 때 확인한다. split은 에피소드 번호의 일의 자리가 0~7이면 train, 8이면 validation, 9이면 test다. 다른 워커 수와 중단 후 재개에도 같은 그룹이 유지된다. 각 split의 offset은 누적 결정 수다.

- manifest에는 설정·빌드·Git·학습 교사의 버전, 탐색 예산, 기본 seed를 기록한다. 시드와 결과, 에피소드 번호는 모델 입력에서 제외한다.
- `visits`, `pi`, `prior`, `q`, `variance`, `relative`는 각각 64개다. `observed`가 꺼진 항목의 Q와 분산은 알 수 없다. 분산은 방문한 탐색 반환의 2차 적률에서 평균 제곱을 뺀 값이다. 상대 Q는 방문한 행동 사이에서만 중심화한다.
- 방문 빈도의 1/τ 거듭제곱을 정규화한다. 학습용 에피소드에서는 τ=0.6으로 표집한다. 비교 평가 시에는 최다 방문과 고정된 동점 규칙을 사용한다. 후보별 같은 차수의 탐색은 같은 미래 추첨 시드를 쓰도록 설정할 수 있다. 실제 게임의 추첨과는 독립이다.
- `step`, `selected`, `score`, `reward`는 결정 순번, 실행 행동, 직전 점수와 해당 결정의 점수 증가량이다. 완료한 에피소드에서만 `remaining_return = 최종 점수 − 직전 점수`로 계산한다. 시간 제한 종료는 `return_valid=false`로 가치 손실에서 제외한다. 물리 오류가 난 에피소드는 학습용으로 봉인하지 않는다.

### 관측 오차

`validation-residuals-v2`는 검증 데이터, 카메라 프로필과 가중치에 연결된 기록이다. 위치 기반 매칭으로 분류 혼동, 누락과 추가 검출을 분리한다. 크기, 밀집도, 합성 직후 여부 및 속도대별 최대 512개 오차 벡터를 reservoir sampling으로 뽑는다. 누락된 조건에서는 속도, 크기, 밀집도, 합성 여부 순으로 일치하는 표본을 우선한다. 관측에서 직전보다 객체 수가 늘지 않은 경우를 합성의 근사치로 본다. 표본이 없는 타입은 그대로 두고 그 목록을 결과에 남긴다. 일치하지 않는 UI가 관측되면 해당 오류 프로필로 자율 행동 학습을 시작하지 않는다. 입력 시각과 유효 시간의 검사는 실제 RGB API에서 별도로 수행한다.
