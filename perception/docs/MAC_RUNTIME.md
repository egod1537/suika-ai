# Mac 연구 런타임

현재 브랜치는 공통 큐, 독립 시뮬레이션, 공개 RGB 인식과 정책 단독 추론을 함께 개발한다. 초기 기준은 `b46af47`이다. 이전 2대 구성의 경로 `perception/runtime`은 과거 실행 전용으로 보존한다. 모든 신규 job은 `SUIKA_RUNTIME` 아래에 저장한다. Git으로 코드만 이동한다. macOS arm64의 사용자 계정에서 아래 명령을 실행한다.

```sh
cd ~/proj/suika-ai-p1/perception
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export SUIKA_RUNTIME="$HOME/proj/suika-ai/runtime"
export PYTHONPATH="$PWD"
umask 077
uv sync --frozen --system-certs --python 3.12 --extra operator --extra audit
.venv/bin/python scripts/mac_services.py controller start
sh scripts/mac_runtime.sh doctor
sh scripts/mac_runtime.sh ping
sh scripts/mac_runtime.sh profiles
sh scripts/mac_runtime.sh submit runtime-check
sh scripts/mac_runtime.sh submit native-full
sh scripts/mac_runtime.sh list
```

기본 실행 디렉터리와 데이터 위치가 다른 이유는 사용자 작업 트리를 보존하기 위해서다. 같은 계정에서 런타임 루트가 0700이고, 서비스에 넘긴 변수와 CLI의 값이 같아야 한다. controller는 로그인 세션의 사용자 LaunchAgent이다. SSH 종료에는 영향받지 않으며 재부팅이나 로그아웃 후 로그인 전 동작은 보장하지 않는다.

## 작업 운용

```sh
sh scripts/mac_runtime.sh status "$JOB_ID"
sh scripts/mac_runtime.sh logs "$JOB_ID"
sh scripts/mac_runtime.sh pause "$JOB_ID"
sh scripts/mac_runtime.sh resume "$JOB_ID"
sh scripts/mac_runtime.sh artifacts "$JOB_ID"
sh scripts/mac_runtime.sh result "$JOB_ID"
```

`stop`은 소유한 작업의 종료 요청이다. `pause`는 안전한 경계에서 체크포인트를 기록하고 자원을 반환한다. 상태가 paused로 바뀐 후에만 재개한다. `--key`가 같은 요청은 중복 실행하지 않는다. 이전 단계가 필요하면 `--after`에 job ID를 전달한다. 데이터와 모델은 성공한 작업의 산출물 ID를 지정한다. 샘플 명령에서 ID를 가리키는 환경변수는 실제 레지스트리 값으로 설정한다.

```sh
sh scripts/mac_runtime.sh submit native-check
sh scripts/mac_runtime.sh submit planning-check
sh scripts/mac_runtime.sh submit sim-contract
sh scripts/mac_runtime.sh submit capture-public-1000
sh scripts/mac_runtime.sh submit capture-public-10000
sh scripts/mac_runtime.sh submit mps-check
sh scripts/mac_runtime.sh submit cnn-batch --dataset-id "$DATA_1K"
sh scripts/mac_runtime.sh submit cnn-100 --dataset-id "$DATA_1K"
sh scripts/mac_runtime.sh submit cnn-pilot --dataset-id "$DATA_10K"
sh scripts/mac_runtime.sh submit ppo-cpu-smoke
sh scripts/mac_runtime.sh submit ppo-mps-batch
sh scripts/mac_runtime.sh submit ppo-mps-100
```

## 한도와 기록

- 사용자가 소유하는 임의 서비스, VM, 컨테이너를 종료하지 않는다. 모든 heavy 작업은 같은 큐와 watchdog을 거친다. 실행 중인 revision을 바꾸지 않는다. 이전 운영 명령은 호환성 확인용이다.
- MPS 1개, allocator fraction 0.40, 프로세스 RSS 5 GiB, 트리 8 GiB, 드라이버 6 GiB 및 권장 working set의 40% 중 낮은 경계, 여유 디스크 20 GiB와 신규 산출물 예상량을 적용한다. allocator 한도는 GPU 사용률이 아니다. [PyTorch 메모리 설정](https://docs.pytorch.org/docs/stable/generated/torch.mps.set_per_process_memory_fraction.html)
- CPU는 워커 및 라이브러리 스레드 수와 nice 10으로 제한한다. 호스트 CPU와 프로세스 CPU는 각각 전체와 한 코어를 100%로 잡는다. CPU RSS와 GPU 메모리는 별개로 보고한다. 권한이 없는 온도와 GPU 점유율은 null이다.
- 상태와 산출물은 `jobs.sqlite3`, 작업별 원본 기록은 `runs/<job_id>`에 있다. 공유 safety-stop은 원인 확인 전에는 지우지 않는다. 기존 사용자 데이터는 정리하지 않는다. 현재 시각은 UTC로 기록한다.

## 실험 판정 기준

독립 Box2D 공개 상태 64개 위치의 원래 점수로 평가한다. 공개 조작 가능 여부로 구성한 합법 마스크를 사용한다. GT, 관측 오차, RGB 폐루프 조건을 분리한다. 탐색 성적은 actor 승격에 쓰지 않는다. 검증 seed는 `seed_for("game","validation",28131,i)`로 고정한다. 모델 선택 후 `test` 스트림에서만 최종 평가한다.

정책 단독 비교에서는 유효하지 않은 제안이나 물리 오류가 없고 batch 1 결정 p95가 40 ms 이내인 후보를 우선한다. 100개 검증 seed에서 평균 점수가 높은 후보를 선택하고 동률이면 중앙값과 낮은 지연을 순서대로 본다. 동일 seed 쌍의 평균 차이와 bootstrap 95% 구간을 함께 기록한다. 0을 포함하면 우월성을 주장하지 않는다. PPO는 decision 단위 할인 0.995, GAE 0.95와 점수 단위 32를 사용한다. 에피소드 성적은 할인하지 않은 실제 점수다. 이 세대에서는 합법 이산 drop만 지원한다. 관측 불충분 시 제안을 보류한다.

### 선택용 검증과 별도 재확인

PPO 학습 중에는 `validation`의 앞쪽 8~24개 seed를 소규모로 점검한다. 100개 validation 비교에는 이 부분집합이 포함된다. 상위 후보의 재확인에는 별도 `promotion` 스트림의 100개 게임을 사용한다. 학습 중 평가를 하지 않은 상태로 고정해 둔다. 최종 선택은 유효한 100개 종료, 오류·불법 제안 0건, 정책 단독 p95 40 ms 이내를 만족하는 후보 중 평균, 중앙값, 낮은 p95 순이다. 최고 후보의 RGB 검증에서 오류·불법 제안과 지연을 다시 점검하고 가중치 및 전처리를 동결한 후에만 test를 실행한다. test 결과를 보고 재선택하지 않는다.

탐색 교사 비교에서는 `validate-mcts`를 초기 기준으로 둔다. 동일한 100개 validation seed에서 16개 simulation, 후보 8개, 최대 2수 예산을 함께 적용한다. UCT c=12이며 prior를 사용하는 경우 모든 후보를 한 번씩 방문한 뒤 PUCT c=24를 사용한다. Q의 단위는 점수다. 모델 이전의 조건은 100쌍 모두 정상 종료, 중앙값 비감소, 3,000회 paired bootstrap 평균 차이의 95% 하한이 0 초과, 결정 p95 150 ms 이하, 자원 중단 없음이다. 충족하지 않으면 초기 교사를 유지한다. 기본 1회차 비교에서 배포용 신경망을 선택하지 않는다. 새로운 탐색과 모방학습은 운영자 큐의 별도 작업으로만 진행한다.

## 메모리 경고 뒤 확인

`warning_pressure` 상태가 연속되어 중단됐을 때 사용자 서비스, VM, 컨테이너는 그대로 둔다. 경고가 사라졌다는 이유만으로 재개하지 않는다. 원인 조치 및 승인 절차가 필요하다. 일반 `retry`와 웹 요청은 이 상황의 해제 수단이 아니다. 512개 위치를 쓰는 웹 평가와 브라우저 녹화·수집은 새 실행기에서 단독으로 실행한다.

`scripts/mac_pressure_report.py`는 원래 실행한 코드와 설정이 일치하는지, 한 번의 정상 종료된 경고 중단인지, 자식 프로세스가 남았는지, 최근 상태 및 체크포인트가 유효한지 확인만 한다. 동일한 요청의 파일과 승인된 저장소 버전을 보존해야 한다. 학습 상태 파일의 해시는 복원 전에 비교할 수 있다. 이전 형식의 웹 평가에서는 개별 판의 파일 해시가 없으면 `episode_hashes=false`로 표시한다. 이 점검은 읽기 전용이며 안전 잠금과 실행 이력을 변경하지 않는다.

### 단독 학습 재개

실행 중인 작업과 대기 중인 작업이 모두 없고 메모리 및 스왑 추세가 정상일 때 운영자가 중단 내역을 검토한다. `rt backup`으로 원장을 백업한 뒤 승인받은 작업 한 건에 한해 다음 절차를 사용한다. 일반 지원 범위는 `classic512`의 `web-ppo-mps-long` 단독 학습이다. 웹 평가는 계속 중단 상태로 둔다. 공간 보상 학습은 아래 한 건만 별도로 승인됐다.

1. `scripts/mac_pressure_report.py`의 출력에서 안전 중단 파일의 SHA256, 실행 코드 버전, 단계와 누적 결정 수를 대조한다. 원장의 체크포인트 ID와 저장된 가중치의 체크섬도 확인한다.
2. 동일한 학습 코드와 설정을 보존한 상태에서 비어 있는 컨트롤러를 잠시 중지한다. `python -m scripts.mac_resume_training "$JOB" --approved-notice "$NOTICE_SHA256" --checkpoint "$CHECKPOINT_ID"`를 Mac의 비공개 운영 환경에서 한 번만 실행한다. 이전 코드에 복구 모듈이 없는 경우 별도 검토된 운영 도구로 실행하고 작업의 코드 버전은 유지한다.
3. 컨트롤러를 다시 시작하고 `rt ping`과 해당 작업의 상태를 확인한다. 점검 실패 시 원인을 검토하고 자동 재시도하지 않는다. 실행 성공 시 원래 작업 ID에서 다음 epoch, 가중치 갱신 수와 판 수가 이어지는지 확인한다.

복구 명령은 컨트롤러와 학습기 잠금을 확인한다. 안전 중단 파일, 사전 점검 결과와 체크포인트 사본을 원래 작업 폴더의 `pressure-review-*`에 보관한다. 승인 내역과 큐 상태는 원장에 함께 반영한다. 작업을 실행할 때는 스케줄러의 사전 점검과 자원 감시가 다시 적용된다. 이 명령은 대시보드에서 제공하지 않는다.

### 공간 보상 B6의 한 차례 복구

2027년 1월 1일 15시 00분 UTC에 정상 종료한 [B6 시드 101131](../configs/long_horizon/recovery_b6.json) 한 건은 다른 CPU 실험이 끝난 뒤 단독으로 재개한다. 원래 작업 경로와 Python 환경, 컨트롤러 코드 `4d3ef4e`를 유지한다. 위 절차에서 운영 도구만 검토된 별도 작업 트리의 `scripts/mac_resume_training.py`를 사용한다. 이때 기존 실행 디렉터리의 `PYTHONPATH`로 기존 실행기와 레시피를 불러와야 한다. 해당 작업의 원본 요청, 코드와 설정, 중단 영수증, 커서, 두 저널, 가중치 등 파일 열 개의 해시까지 일치해야 한다. 원본 파일은 중단 검토 폴더에 함께 보존한다. 웹 평가, 다른 시드 및 두 번째 경고에는 이 예외가 적용되지 않는다.

진행 표시는 수집한 결정 589,824회까지 갔다. 체크포인트는 287개 구간, 갱신 18,368회, 결정 587,776회, 사이클 3,936개까지다. 저장 이후 기록한 사이클 12개는 기존 저널 복구 기능이 원본과 함께 보관한다. 이어지는 288번째 구간을 다시 계산하고 첫 새 사이클의 시도 번호가 2인지 확인한다. [비용 집계](../planning/long_horizon/campaign_cost.py)는 경고 이전과 이후 실행 시간을 모두 더하고 중단 이력과 재개 지점을 남긴다.
