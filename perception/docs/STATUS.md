# 개발 상태 · Mac 단독 운영

[512개 위치 정책 학습](experiments/PPO_512.md) · [초기 실험 기록](experiments/MAC_PILOTS.md) · [운영과 선정 규칙](MAC_RUNTIME.md) · [SSH 대시보드](DASHBOARD.md) · [관측과 탐색 자료형](DATA_FORMAT.md)

2026-12-31부터 [Classic 웹 화면 실험](experiments/WEB_512.md)에서 512개 위치와 실제 브라우저 RGB를 사용한다. [현황판](https://suika.mangagaki.net)에서 최신 진행 상황을 확인할 수 있다. `feature/mac-standalone-runtime`에서 새 실행을 관리한다. 아래는 초기 진단부터 시간순으로 기록한 이력이다. P0 당시의 자원 차단과 이전 컴퓨터 구성은 과거 상태다.

## 2026-12-28 · P0 이력


**P0 CPU mock 인수 경로 통과.** 학습 시작, optimizer 갱신, 체크포인트 중단·재개, 별도 가중치 export, 평가, 순차 프레임 추론 및 정책 배열 변환을 검증했다. Mac mini의 native MPS 학습은 자원 사전 점검에서 차단됐다.

## 소스와 재현 정보

| 항목 | 확인값 |
|---|---|
| 기존 저장소 / 출발점 | `https://github.com/egod1537/suika-ai`, 로컬 `main`의 `e617111`. 미커밋 상태에서 별도 worktree를 만들었다. |
| 통합 작업 | `feature/perception`, 문서 작성 직전 코드 `4e71f41`. Windows worktree는 `C:/Users/egod1/proj/suika-ai-perception`. 개발 중 원래 `main`이 별도 작업으로 `2a36322`까지 진행된 것을 확인했다. 두 작업 이력은 독립적으로 보존했다. |
| 원격 공유 | 사용자 선택에 따라 `feature/perception-source`에 Perception만 독립 이력으로 게시했다. 문서 작성 직전 공유 코드 `3e25a87`. 초기 공유 커밋의 디렉터리명 개행은 후속 fast-forward 커밋에서 수정했다. |
| 실제 학습 실행 | 통합 revision `049b243456d9d81df2cc1e0d7c82bb67612af3d2`, `configs/train_mock_smoke.yaml`, Python 3.12.10, torch 2.8.0+cpu, NumPy 2.3.5. |
| 식별값 | dataset `945cd49d662a1c3c1e41d4caf8d47f69f170596ef30f5b48c35f48a0eef32e45`, 의존성 lock `91b8f2dda283b0680bd8d3c25b8b4f5b36a7bb1a19913fad33d72dbcb99cfd09`. 설정 hash와 profile은 run manifest에 기록했다. |
| 문서 기준 | Google 설계서 말미의 결정 1–27, 이번 Perception v0.1 명세. 현재 simulator의 기본 설정은 K=11/S=5, 정책 특성 4+K, 64개 위치 행동이다. 확정된 독립 기준은 K=8/S=4, 5+K, 연속 Drop/정수 tick Wait이다. [설계서](https://docs.google.com/document/d/1l9GhVAfSS-WeHl71qTKXTzWcIeZoDEuXcZQCOhKj2b4/edit) |

## 검증 결과

- [x] Windows pytest 16개 통과, POSIX signal 전용 1개 skip. Linux ARM64 컨테이너와 실제 macOS에서 watchdog 테스트 3개씩 통과했다. 가상 한도에서 자식 프로세스에 SIGTERM을 보내 저장 후 종료하는 테스트를 포함한다.
- [x] 단위·통합 검사에 좌표 역변환, 회전 반전, 빈 보드, 동일 cell 충돌, 크기별 shape, irregular Δt, track birth/가림, overflow, 세션 분할, shard 손상, 재개 충돌 및 추론 유효성을 포함했다.
- [x] 576×800 mock 1,000 windows, 고유 프레임 1,189개를 생성했다. 해당 mock-shapes/1 데이터셋의 총 파일 크기는 9,012,279 B였다. 최종 compact 훈련은 가림 라벨을 추가한 mock-shapes/2의 380프레임을 사용했다.
- [x] compact train split 32개 preflight의 loss 12.0492 → 4.6664. step 4 중단 후 step 64로 재개. 최종 validation loss 4.3520, F1@0.025 0.3889. 실제 synthetic 및 관측 화면 지표는 미측정이다. [모델 카드](MODEL_CARD.md) · [원시 요약](P0_RESULTS.json)
- [x] ARM64 Docker 이미지 build, local daemon의 CPU 2개 상한에 맞춘 진단 override로 inspect/stats 및 non-root 실행 확인. 별도 컨테이너에서 step 1 → 2 재개. watchdog 테스트 컨테이너 exit 0, OOMKilled=false. 실제 프로파일의 3 CPU 상한은 Mac에서 별도로 inspect했다.
- [x] Mac mini에 지정 브랜치를 clone하고 `git pull --ff-only`로 동기화했다. 프로젝트 venv와 경량 진단 의존성을 설치했다. 전체 lock의 네이티브 해석은 dry-run까지 확인했다.

## Mac mini 장비 상태

Apple M4, arm64, macOS 26.3.1, 논리 CPU 10, RAM 16 GiB. 최초 점검에서 여유 디스크 약 100 GiB, swap 사용량 4,869.25 MiB, VM pressure level 2(warning)를 관측했다. 반복 확인에서도 warning이 지속됐다. 기존 OrbStack 엔진은 aarch64, VM 6 CPU, 약 7.8 GiB였고 실행 중인 컨테이너는 30개였다.

native run `p0-host-check`의 watchdog이 `preflight_pressure_or_disk`를 기록했다. 당시 여유 디스크 106,888,445,952 B, pressure 2였다. 학습 자식은 시작되지 않았다. 프로젝트 venv는 Python 3.12.13이며 torch 설치·가용성 확인, MPS 연산 smoke와 속도 측정이 남았다. 기존 VM 설정과 작업은 보존했다.

Mac에서 캐시된 경량 이미지로 Compose 컨테이너를 **생성만** 하고 배포 설정을 inspect했다. NanoCpus 3,000,000,000, Memory 및 MemorySwap 각각 4,294,967,296, PidsLimit 256, rootfs read-only, user 10001:10001이었다. 점검용 컨테이너와 네트워크는 제거했다. Mac에서 학습 이미지를 실행한 실적은 없다.

Mac 저장 경로는 `~/proj/suika-ai/perception/runtime/imported/windows-mock-049b243/`이다. Windows에서 만든 compact 데이터, latest.pt, best.weights.pt, preflight, manifest, 평가·속도 요약을 보관했다. 전송 묶음의 SHA-256 일치를 확인했다. Mac에서 생성된 watchdog 기록은 `runtime/runs/p0-host-check/guard.json`이다.

## 다음 인수 조건과 알려진 한계

1. **Mac 실행** — 메모리 압력이 정상인 시간에 프로젝트 lock 설치, MPS availability, watchdog 하의 1 batch, 100 steps, 10분 pilot 순으로 확인한다. MPS fallback은 비활성 상태로 시작한다. 현재 실행 중인 Perception 학습 job은 없다.
2. **P1** — 같은 tick의 독립 렌더러 RGB와 정답을 반환하는 API 및 읽기 전용 tick observer가 필요하다. 제공자와 실제 ROI/type schema를 연결한 뒤 실제 1,000 windows, overlay·속도 방향, 재캡처 hash와 디스크를 검증한다.
3. **P2** — 실제 synthetic 독립 split에서 임계값을 val로 선택하고 모델 동결 후 test를 평가한다. 작은 객체, 같은 cell, 실제 merge, ID swap, 가림과 UI 인식이 주요 검증 대상이다. 10k/100k 확대 여부는 파일 크기와 학습 곡선을 보고 결정한다.
4. **P3** — 권한 있는 관측 화면과 수동 라벨, session 단위 분리 및 viewport 보정이 필요하다. 외부 profile·popup 인식이나 정책 연동은 검증 전이다. 현재는 viewport, blank ROI, confidence와 제공된 overlay/loading 표시를 검사한다. 임의 팝업을 판별하는 학습된 분류기는 없다.

## 2026-12-31 · P0 재확인과 P1 수집 계약

- `origin/main`과 기준 SHA `b46af47f69aad4b6bf7c80360913462db6a54308`가 일치했다. 두 호스트에서 별도 worktree를 사용한다. main과 기존 작업 폴더는 유지했다. [공개용 실행 명세](PERCEPTION_SPEC_v0.2.txt)를 기준으로 삼았다.
- CTest Release 2개와 시뮬레이터 Python 261개가 통과했다. Windows CPython 3.12.10 / torch 2.8.0+cpu에서 P0 16개가 통과했고 POSIX 전용 1개를 건너뛰었다. Mac arm64 CPython 3.12.13 / torch 2.8.0에서 17개가 통과했다. P0 compact mock 1,000개를 다시 만들고 CPU에서 2 epoch 202 step을 완료했다. 최저 val loss는 0.92725였다.
- 첫 Mac 점검에서 pressure level 1, swap 약 4.10 GiB, 설치 후 디스크 여유 약 40 GiB였다. MPS built 및 available을 확인했다. 실행 단계마다 새 점검을 적용한다.
- `configs/dataset_actual.yaml`은 저장소의 50 Hz 물리 설정과 독립 계측 화면을 사용한다. 매 2 tick, 보드 708×1024, viewport 1920×1080, DPR 1이다. C++ 객체 원점에 공칭 반지름을 그린다. 충돌체 오프셋과 회전은 화면에 사용하지 않는다. 공개된 current와 next, 위치, 점수, 상태만 UI에 그린다. 잔상, 미래 토큰과 비공개 타이머를 제외한다. 120 Hz Box2D에서도 4 tick 간격과 재현성을 검사했다.
- `scripts/verify_capture.py --browser --pygame`를 실행해 5개 궤적에서 캡처 없는 step과 동일한 최종 해시를 얻었다. 수집 전후 state hash, 같은 tick의 재캡처, 30개 오버레이(벽 접촉 포함 20개)를 확인했다. 고정 의존성에서 직접 162.7 fps, pygame 보드만 48.1 fps, PNG를 로컬 빈 Chromium canvas에 표시 후 다시 읽기까지 9.91 fps였다. 30장 전체에서 RGB 차이가 없었다. 이는 독립 화면의 표시 경로 측정이다. 실제 서비스 화면과의 유사도 또는 전이 성능은 다루지 않는다.
- C++ `observe()`의 4+K 및 2S+3 계약과 별도 validity를 schema 2에 매핑했다. P0 schema 1은 그대로 읽는다. `BatchSimulator`는 step 도중 동일 tick의 RGB를 읽을 API가 없어 단일 env를 각 프로세스가 소유한다.

## 2026-12-31 · P1/P1.5 데이터와 병렬 수집

커밋 `1303a9c`에서 3회씩 480 windows를 생성했다. 각 회차의 SHA-256은 작업자 1, 2, 4, 6, 8개에서 모두 같았다. 검증·저장을 포함한 중앙값은 초당 38.74, 64.00, 88.79, 94.53, 93.37 windows였다. 가장 빠른 6개를 선택했다. 1개 대비 2.44배였고 전체 호스트 CPU는 평균 약 69%, 생성 프로세스 최대 RSS 합계는 약 553 MiB였다. Windows 온도 정보는 제공되지 않았다. [병렬 측정값](experiments/desktop_sweep.json)

`p1-1k`는 50개 에피소드, 1,600개 고유 프레임, 1,000개 windows, 52,834,966 B(봉인 파일 제외)다. 800/100/100으로 분리했고 장애 없이 초당 100.31개를 승인했다. 3개 후보 크기에서 stride 4 중심 셀 충돌은 모두 0이었다. 가장 작은 지름은 약 9.48/18.97/28.45 px였다. 0~8번 종류가 관측됐고 9·10번은 이 표본에 없었다. 13개 종료 프레임을 포함한다. [검증 및 처리량](experiments/p1-1k.json)

`runtime/audit/`에 독립 카메라의 수집 전용 오버레이를 보관한다. `runtime/data/` 아래 봉인된 폴더는 불변이다. 손상 또는 중단을 주입한 테스트에서 시드 고정 재시도, 최대 2회 재시도, 디스크 거부, 정상이던 shard 보존과 재개를 확인했다. Mac은 오프라인 학습 및 검증을 담당하므로 시뮬레이터 wheel 없이 사용한다.

## 2026-12-31 · Mac 단독 실행과 정책 단독 추론으로 전환

명세 01~04가 앞선 분산 수집 계획을 대체한다. 과거 Windows 데이터와 체크포인트는 보존한다. 새 독립 프로필의 기준 실험에는 Mac에서 생성한 자료만 쓴다. 운영 방법과 인수 기준은 [공통 실행기](MAC_RUNTIME.md)를 참조한다.

- `96b140c` 단일 SQLite WAL 큐와 로컬 IPC, 독립 watchdog, launchd. 테스트 6건 통과. 제어기를 내린 동안 진행 중인 작업이 계속 실행됐으며 4/40의 경계에서 저장하고 4부터 재개하여 40을 완료했다. 최초 launchd 재등록의 일시적 오류 5를 확인하고 지연 후 재시도하도록 수정했다.
- `e25561e` Apple Clang의 PhysX NEON 컴파일 오류를 빌드 디렉터리의 VFS overlay로 처리했다. SDK 원본은 변경하지 않았다. arm64 Release 빌드와 CTest 2건 통과. 최초 Python 회귀에서 웹 패키지 파일과 pygame이 빠져 4건 실패했다. 패키지 연결과 고정 의존성 설치 후 비공개 배경 한 건이 남아 별도 로컬 fixture 검사로 분리했다. `daad3c1`에서 원래 세션 격리 검사 포함 261건 통과, 로컬 fixture 1건 생략. 인지 모듈은 `e25561e`에서 45건 통과.
- 독립 모니터의 첫 프로필로 240개씩 수집한 처리량은 작업자 1, 2, 4개에서 초당 38.94, 64.31, 85.97개였다. 세 실행의 manifest SHA256은 동일했다. 네 작업자 직후 호스트 경고 한 번으로 다음 요청이 실행 전에 차단됐다. 이 때문에 이후 수집에서는 2개를 쓴다. 초기 MPS 4개 배치의 압력 중단과 2개 배치의 회복 이력도 구분한다.
- `35595f2` 독립 Box2D 공개 상태 120개에서 exact와 fast의 보상, 이벤트, 틱, 상태 해시가 일치했다. 복원 p50은 각각 3.909 ms와 0.016 ms였다. 미래 RNG를 바꿔도 같은 탐색 seed에서 방문 수와 보상 합이 일치했다. 2,048개 표본의 토큰 비율과 설정 확률 간 최대 절대차는 0.0129였다.
- 같은 256회 탐색을 1/2/4개 프로세스에 분배했을 때 중앙값은 571.4/273.5/140.1 ms였다. 350 ms 예산에서 완료한 중앙값은 164/329/515회였다. 루트 합산은 방문 수와 보상 합을 각각 더한다. C++ BatchSimulator의 고정 작업 처리 속도는 같은 실행의 순차 기준 대비 0.99/1.88/3.50배였다.
- 공개 관측 프로필 `configs/default.json`의 1,000개와 10,000개 RGB window를 새로 생성했다. 큰 데이터는 500개 episode, 16,000개 frame, 8,000/1,000/1,000개 window로 분리했다. SHA256은 `29b28391daef810782fd15d839ff897aedc3dd568565e4167e7962a8bc50167c`이다. 99.50초, 실패 0건, 최고 등급 표본 0개다. MPS FP32 batch 2, 누적 8의 100 step은 40.8초, 별도 10k 입력 64 step pilot은 37.5초에 끝났다.
- 검증용 20개 공통 seed에서 무작위 297.4, 접촉 휴리스틱 489.6, 1수 555.6, 2수 676.0, 확률적 MCTS 668.0점의 평균을 기록했다. 물리 오류는 없었다. 마지막 세 방법은 공간적으로 분산한 8개 후보를 사용한다. MCTS의 16회 × 최대 2수 계산 예산은 다른 방법보다 크다. 이 수치는 최종 test가 아니다.
- `b7b580e` 공유 상태 참조 문제를 수정한 뒤 탐색 및 PPO 9건 통과. Mac CPU 4,096 decision의 PPO smoke와 MPS 1 batch, 양쪽 100 optimizer step을 통과했다. 3,200개 decision의 짧은 학습은 CPU 4.33초, MPS 4.83초였다. 별도 모델 평가와 초기화 비용을 포함한 수치다.

## 2026-12-31 · Classic 웹 화면과 512개 위치

[웹 실험 기록](experiments/WEB_512.md)에 데이터 분리, CNN과 정책별 성능, 실제 브라우저 입력, 전체 재생과 한계를 정리했다. 웹 평가 당시 `3c0233d`에서 Mac의 `perception-check` 82건과 `dashboard-check` 8건이 통과했다. 대시보드 경고는 1건이다. 개별 실행한 `planning-check` 35건과 `runtime-check` 8건은 인지 모듈 테스트에도 포함된다.

첫 20판 평가에서 16판을 완주했다. 정상 종료한 판 중 최고점인 1,802점의 투하 187개를 전부 재생한 뒤 사용자 PC에서 동영상의 처음, 중간, 끝을 열어 보았다. 이후 보정한 코드로 새 평가를 수행하던 중 메모리 경고가 발생해 다섯 판과 별도 MPS 학습 327,680회 결정에서 중단했다. 새 브라우저 병렬 실행 제한과 체크포인트 검사는 아직 Mac 회귀 테스트 전이다. 공개 현황판은 `54c33f6`에서 HTTP 200, 갱신, 모바일 표시, 운영자 요청 거부를 확인했다.
