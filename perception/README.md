# Suika AI 연구 환경

[이동헌 영상 기반 학습 후보 60개](docs/experiments/next/LEE_BACKLOG.md) · [A05S 모델 검증](docs/experiments/next/EDGE_ATTENTION.md) · [학습 후보 JSON](configs/experiments/lee_backlog.json)

[실시간 학습 현황](https://suika.mangagaki.net)은 로그인 없이 열린다. [웹 화면 실험](docs/experiments/WEB_512.md)은 기존 로컬 브라우저에서 512개 위치를 선택하는 신경망을 검증한다. Mac에서 데이터 생성, 정책 학습, 시각 인식과 평가를 실행한다. [SSH 대시보드](docs/DASHBOARD.md), [공통 실행기](docs/MAC_RUNTIME.md)와 [실험 기록](docs/STATUS.md)에서 현재 명령과 측정치를 확인할 수 있다. 최종 제안기는 공개 RGB와 추정된 상태만 사용한다. 탐색은 비교와 교사 데이터 생성에만 사용한다.

아래 P0·P1 명령은 과거 환경의 테스트와 API를 설명한다. 현재 운영 작업은 Mac의 공통 큐에 제출한다. 데스크톱은 개발, Git, 인증된 연결과 브라우저 열람을 담당한다.

## 합성 퍼즐 Perception 초기 API

공개 RGB 프레임에서 객체와 UI를 추정하는 PyTorch 모듈이다. 학습용 캡처와 화면 추론은 별도 API를 사용한다. 독립 도형 mock으로 학습, 체크포인트 재개, 검증, 추론과 정책 배열 변환까지 실행할 수 있다. 2026-12-28 실행 결과와 Mac 장비 상태는 [진행 기록](docs/STATUS.md)에 있다.

## 로컬 CPU에서 재현하기

이 디렉터리를 작업 경로로 사용한다. `uv.lock`은 Windows AMD64, macOS arm64, Linux aarch64 환경을 포함한다. Windows 검증에는 Python 3.12.10을 사용했다. 프로젝트 전용 환경을 준비하고 그 환경의 Python으로 실행한다.

```sh
uv sync --frozen --system-certs
uv run --frozen python -m perception.cli doctor
uv run --frozen python -m pytest -q
```

빈 실행 경로에서 다음 순서로 320개 mock window를 생성한다. 빠른 진단용 설정은 144×200 캡처를 72×100 보드 입력으로 변환한다. 첫 학습을 optimizer step 4에서 중단하고, 동일한 설정으로 step 64까지 재개한다. 생성기는 이미 존재하는 데이터셋에 대해 오류를 반환한다.

```sh
python -m perception.cli make-mock --compact --windows 320 --out runtime/data/mock-compact
python -m perception.cli train --config configs/train_mock_smoke.yaml --stop-after-steps 4
python -m perception.cli train --config configs/train_mock_smoke.yaml --resume runtime/runs/mock-compact/latest.pt
python -m perception.cli evaluate --checkpoint runtime/runs/mock-compact/best.weights.pt --dataset runtime/data/mock-compact --split test
python -m perception.cli benchmark --checkpoint runtime/runs/mock-compact/best.weights.pt --dataset runtime/data/mock-compact
```

기본 viewport로 1,000개 window를 생성하는 명령도 검증했다.

```sh
python -m perception.cli make-mock --windows 1000 --out runtime/data/mock
```

## 모델과 화면 추론

| 구성 | 기본 크기 및 동작 |
|---|---|
| 보드 | 4개 RGB 프레임, FP32 `[B,4,3,400,288]`. ROI를 letterbox 처리하고 0–1로 스케일한다. 비교 해상도는 144×200, 216×300이다. |
| Backbone | 채널 결합 후 stride 2 stem, 32/64/96/128 채널의 stage. 각 stage는 3배 확장 depthwise residual block 2개, GroupNorm, SiLU를 사용한다. |
| FPN / 시간 | stride 4/8/16 특징을 64채널로 투영하고 명시적인 크기로 상향 합산한다. 실제 상대 시각 4개와 유효 비트 4개를 투영해 더한다. |
| Dense heads | 100×72 격자마다 클래스 8, offset 2, log-radius 1, velocity 2, omega 1, quality 1채널. 품질 보조 손실의 기본 가중치는 0이다. |
| UI | current, next, score, state ROI를 각각 96×32로 변환한다. 공유 3단 CNN과 독립 head로 두 타입, drop x, 점수 6자리, 상태 4종을 추정한다. |
| 연산량 | K=8, S=4일 때 722,094 파라미터. 보드 및 UI Conv/Linear 합계 1,788,114,432 MAC, 곱셈과 덧셈을 각각 세면 약 3.58 GFLOP. 정규화, 활성화, 전후처리는 추정에서 제외했다. |

`inference.Predictor`의 구현은 `perception.inference.predictor`에 있다. `PublicView`의 입력은 RGB, 실제 timestamp, session, profile 및 선택적인 공개 이벤트다. 새 세션과 시각 불연속에서 tracker를 초기화한다. 한 프레임으로 시작하면 속도는 unknown이다. 추론 CLI는 `infer --checkpoint --profile-id --frames ... --timestamps ...`를 지원한다. 평가가 끝난 profile의 가중치와 동일한 viewport 및 클래스 의미가 필요하다.

`policy_state([observation], profile)`은 `objects[B,128,5+K]`, 객체·특성 mask, confidence, overflow, global 배열 및 유효성을 반환한다. 호출자는 `policy_ready`를 검사한다. 배포 가중치의 기본 추론은 미교정 상태다. mock 검증만으로 자동 조작을 활성화하지 않는다. [데이터 및 정책 계약](docs/DATA_FORMAT.md)

## 학습 산출물

AdamW, cosine decay, 최대 500 step 또는 전체 optimizer step의 5%까지 warm-up, gradient clipping 1.0을 사용한다. MPS 기본 batch 4·누적 4, Docker CPU batch 2·누적 4이다. 각 epoch에 검증하고 기본 patience는 5다. 시작 시 32개 train window 반복 학습, 손실 하락 확인, 예측 overlay 저장을 수행한다.

실행 디렉터리에 `run.json`, `preflight.json/png`, `epochs.jsonl`, `latest.pt`, `previous.pt`, `best.pt`, `best.weights.pt`가 생성된다. train checkpoint에는 optimizer·scheduler·RNG·epoch 내 샘플 위치가 포함된다. 재개는 신뢰하는 실행의 체크포인트를 사용한다. 추론용 `.weights.pt`는 weights-only 로딩을 사용한다. 타깃·손실 수식과 측정값은 [모델 카드](docs/MODEL_CARD.md)에 있다.

## Mac mini 운영

신규 실험은 [Mac mini 실행 절차](OPERATION.md)에서 시작한다. [입력·결과 규격](docs/experiments/next/SCHEMAS.md) · [기준선](docs/experiments/next/BASELINE_REPORT.md) · [인식](docs/experiments/next/PERCEPTION_REPORT.md) · [정책](docs/experiments/next/POLICY_EXPERIMENTS.md) · [후보 선택](docs/experiments/next/SELECTION.md)

`scripts/doctor_mac.sh`로 메모리 압력, swap, 디스크, 기존 부하를 확인한다. `bootstrap_mac.sh`는 프로젝트 venv에 잠긴 의존성을 설치한다. `sync_code.sh`는 지정된 origin과 브랜치를 확인하고 깨끗한 checkout에서 fast-forward한다.

| 방식 | 실행·중단 계약 |
|---|---|
| 네이티브 MPS | `run_train_native.sh`가 `start / status / stop / resume`, run ID, `--stage batch / 100 / pilot / train`을 받는다. `batch`는 독립적인 1-batch 진단이다. 다음 단계는 새 run으로 시작한다. 100-step 이후에는 같은 run에 `resume`과 다음 stage를 지정할 수 있다. |
| 프로세스 | 외부 supervisor가 분리된 세션에서 단일 job을 소유한다. PID와 생성 시각, advisory lock, heartbeat, 종료 이유와 stdout/stderr를 `runtime`에 기록한다. nice 10, OMP/BLAS 3, torch 3/1 threads, workers 0, FP32를 적용한다. |
| 예산 | MPS의 per-process fraction 0.40은 Metal 권장 working set 기준이다. 프로세스 RSS와 Metal driver 할당을 별도로 기록한다. nice 값은 상대 CPU 우선순위다. [PyTorch MPS 메모리 API](https://docs.pytorch.org/docs/stable/generated/torch.mps.set_per_process_memory_fraction.html) |
| watchdog | 10초 간격. critical 즉시 중단. warning, 단일 프로세스 RSS 5GiB 이상, 여유 디스크 20GiB 미만, 시작 대비 swap 1GiB 이상 증가 중 하나가 3회 지속되면 SIGTERM을 보낸다. 30초 후에도 살아 있으면 소유한 job group을 종료한다. 시작 전 warning 또는 부족한 디스크는 즉시 차단한다. |
| 시간 | 1 batch 최대 3분, 100 steps와 pilot 각각 최대 10분, 본 학습 최대 60분. 재시작은 명시적인 실행 명령으로 수행한다. |
| Docker CPU | `run_cpu_container.sh`는 ARM64 이미지와 Compose를 사용한다. CPU 3, RAM 및 RAM+swap 각각 4GiB, PIDs 256, non-root, 읽기 전용 소스와 루트, 쓰기 가능한 runtime 및 제한된 임시 공간을 사용한다. inspect, stats, 종료 코드와 OOMKilled를 점검한다. Mac 호스트의 Docker VM 설정은 별도로 관리한다. [Docker 자원 설정](https://docs.docker.com/desktop/settings-and-maintenance/settings/) · [Docker GPU 지원 범위](https://docs.docker.com/desktop/features/gpu/) |

P0 당시의 메모리 경고와 이후 조치는 [실행 이력](docs/STATUS.md)에 기록했다. 현재 Mac에서는 [512개 위치 선택 신경망의 MPS 학습](docs/experiments/PPO_512.md)을 단독 실행할 수 있다.
