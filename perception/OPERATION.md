# Mac mini 실험 운영

[기존 런타임](docs/MAC_RUNTIME.md)과 [대시보드](docs/DASHBOARD.md)는 같은 컨트롤러와 실행 원장을 사용한다. [실험 설정](configs/experiments/next.json)과 [선택 기준](docs/experiments/next/SELECTION.md)을 먼저 확인한다. 브랜치는 `feature/next-milestone-experiments`이다. 아래 명령의 시작 위치는 그 브랜치의 macOS arm64 작업 트리다.

## 처음 시작하기

```sh
cd ~/proj/suika-ai-p1/perception
umask 077
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export SUIKA_RUNTIME="$HOME/proj/suika-ai/runtime"
export PYTHONPATH="$PWD"
rt() { sh scripts/mac_runtime.sh "$@"; }
git status --short
git rev-parse HEAD
uv sync --frozen --system-certs --python 3.12 --extra operator --extra audit
rt doctor
.venv/bin/python scripts/mac_services.py controller start
rt ping
rt list
```

이미 운영 중이면 기존 서비스를 사용한다. 소스나 가상환경 변경 전에 대기·실행 중인 작업과 재개할 체크포인트를 확인한다. 실행 중에는 같은 작업 트리를 갱신하지 않는다. 컨트롤러와 명령행 양쪽에서 같은 작업 트리와 0700 런타임 루트를 사용한다.

```sh
rt submit runtime-check
rt submit native-full
rt submit native-check
rt submit perception-check
rt submit dashboard-check
rt submit nm-mps-check
rt list
```

첫 빌드에서 네이티브 검증까지 걸리는 시간이 가장 길다. 각 작업의 `job_id`를 확인하고 `rt wait "$JOB_ID"`의 결과가 `succeeded`인지 확인한다. 이미 빌드한 작업 트리에는 `native-incremental`이 있다. `--after`로 선행 작업을 명시할 수 있다. 큐와 자원 보호는 컨트롤러가 담당한다. MPS 학습은 한 번에 하나이고 CPU 작업자는 최대 4개다. 브라우저 수집은 학습과 순차 실행한다. 물리 상태 기반 PPO와 고정된 관측 자료를 이용한 학습은 Mac에서 단독으로 실행된다.

### 여유 공간과 입력 확인

`df -k "$SUIKA_RUNTIME"`와 `rt doctor`를 먼저 확인한다. 새 실험, 실화면 검증·녹화, 웹 내보내기, 운영 화면 빌드 및 증분 네이티브 빌드는 남길 30 GiB에 해당 작업과 함께 실행되는 작업의 예상 사용량을 더해 검사한다. `low_disk`이면 이미 실행 중인 예약이 끝난 후 다시 확인한다. 실제 파일이 늘어 한도를 넘을 수 있는 경우 작업을 보류한다. 다른 사용자의 캐시나 이전 원본은 지우지 않는다. 압력과 스왑 이상은 별도로 처리한다.

이미 등록된 데이터의 학습·재평가, 화면을 띄우지 않는 PPO와 MCTS, 운영 콘솔은 맥 단독으로 실행한다. 웹 검증을 새로 만들려면 사용자가 제공한 기존 로컬 브라우저 입력이 필요하다. 이번 환경의 대체 로딩 경로는 `$SUIKA_RUNTIME/viewer.sock`이다. 소유자가 일치하고 그룹과 다른 사용자 권한이 없는 유닉스 소켓만 허용한다. 음원은 요청하지 않는다. 작업 중 새로운 브라우저를 열 때 필요한 입력이 사라졌다면 해당 작업의 기록을 확인하고 원래 권한 범위에서 연결이 회복된 뒤 재개한다.

### 현재 맥미니의 저장 위치

`~/proj/suika-ai/runtime`은 `/Volumes/DockerSSD/Suika-AI/runtime`을 가리킨다. 작업별 체크포인트, 결과, 학습 자료와 SQLite 실행 원장은 외장 SSD에 쓴다. 기존 명령과 LaunchAgent는 같은 홈 디렉터리 경로를 사용한다. 학습 큐를 돌리는 동안 SSD를 연결해 둔다.

맥에서 Python의 외장 볼륨 접근을 허용한 뒤 LaunchAgent에서 SSD 읽기와 쓰기를 확인했다. 컨트롤러와 두 대시보드를 LaunchAgent로 다시 올렸고 진행 중인 학습과 대기열이 이어지는 것을 확인했다. 외장 볼륨 접근 요청이 다시 표시되면 맥 화면에서 확인한다. 외장 런타임을 쓰는 새 LaunchAgent의 로그는 내부 디스크의 `~/Library/Logs/Suika-AI/`에 둔다.

외장하드의 `/Volumes/외장하드/Suika-AI/training-*`에는 전환 시점의 일관된 `jobs.sqlite3`, 실행 기록·자료·기존 원장 백업을 담은 `training-runs.tar`, `SHA256SUMS`가 있다. 이 사본은 해당 시점까지의 기록이다. 복구할 때는 체크섬을 검사하고 별도 복원 폴더에 푼 뒤 같은 코드 버전과 실행 ID를 확인한다. Cloudflare 설정과 인증 자료는 기존 내부 저장소에 둔다.

맥에서 `~/.local/bin/suika-ledger-backup`을 실행하면 학습 중에도 원장의 일관된 사본을 외장하드의 `Suika-AI/ledger-backups/`에 직접 만든다. 이 명령의 백업 범위는 SQLite 원장이다. 모델 가중치와 학습 자료는 전환 시점의 전체 보관본에 있다. 외장하드가 연결되지 않았으면 오류를 반환한다. 다른 장비에 설치할 때는 [원장 백업 도구](scripts/mac_backup_ledger.py)에 런타임 경로와 백업 볼륨 UUID를 지정한다.

## 계획과 실행

```sh
rt experiments plan --matrix nm-a00-smoke nm-t01-smoke --dry-run
rt experiments run --matrix nm-a00-smoke nm-t01-smoke
rt list
rt status "$JOB_ID"
rt logs "$JOB_ID" --limit 10
rt wait "$JOB_ID"
rt experiments report --run "$JOB_ID"
rt artifacts "$JOB_ID"
```

`plan`은 실행 수, Git 버전, 설정 해시, 변경점, 한도, 자료 ID와 누락된 입력, 출력 경로를 보여 준다. 직렬 실행이므로 디스크 용량은 요청별 상한의 합, 메모리는 단일 실행 최대 예약량이다. 추정 시간은 상한과 구분한다. 명시된 실험 예산은 작업 요청으로 늘릴 수 없다. 실험 하나를 다시 쓸 때는 설정·체크포인트·시드·버전·의존성이 동일한 기존 결과부터 확인한다. 완료된 실험과 같은 지문을 가진 요청은 재학습을 일으키지 않는다.

```sh
rt experiments plan --matrix nm-a00-confirm nm-s02-confirm --train-seeds 41 73 97 --dry-run
rt experiments run --matrix nm-a00-confirm nm-s02-confirm --train-seeds 41 73 97 --after "$MPS_CHECK_ID"
rt experiments compare --runs "$A00_41" "$S02_41" --split val
rt experiments sensitivity --runs "$CLEAN_VALIDATION" "$NOISY_VALIDATION"
rt experiments select --runs "$A00_41" "$A00_73" "$A00_97" "$S02_41" "$S02_73" "$S02_97"
```

위 대문자 변수는 앞 단계가 반환한 실행 ID다. `compare`의 첫 실행이 기준이다. `select`는 학습 시드, 검증 경기, 완료 여부, 정책 버전, 체크섬 및 결정 예산을 검사하고 대응 구간과 동일 시간 기준 표를 만든다. 동결한 시험 자료는 `select`에서 제외한다. 최대 32개씩 계획하고 현재 큐의 빈자리와 안전 여유를 확인한다.

관측 오차의 영향은 `sensitivity`에 깨끗한 입력의 검증 ID와 오차를 넣은 검증 ID 순으로 넘겨 구한다. 같은 정책 가중치와 평가 코드, 시드, 한도 및 설정을 사용한 검증 2개가 필요하다. 오차 자료의 SHA-256을 기록하며 이 비교에는 승격 판정을 하지 않는다. `compare`는 동일한 관측 조건을 계속 요구한다. 결과의 `train_seed`는 행동 모델을 만든 훈련의 시드이고 `cohort_seed`는 평가 게임 집합의 시드다.

## 입력 연결

`rt artifacts`의 등록 ID를 쓴다. 체크포인트와 자료의 경로를 직접 넘기지 않는다. 같은 `--checkpoint-ids`라도 추론과 학습에서 연결 방법이 다르다. 추론은 각 모델에 같은 검증 게임을 제공한다. 추가학습은 각 학습 시드에 같은 순서의 부모 하나씩을 연결한다.

```sh
rt experiments plan --matrix nm-b00 nm-p01 --dataset-id "$VISION_DATA" --checkpoint-id "$CNN" --dry-run
rt experiments plan --matrix nm-screen-sensor --dataset-id "$DECISIONS" --checkpoint-id "$CNN" --dry-run
rt experiments plan --matrix nm-screen-policy --dataset-id "$STATES" --checkpoint-ids "$BASE_ACTOR" "$NEW_ACTOR" --dry-run
rt experiments plan --matrix nm-clean-pilot nm-noise-pilot --dataset-id "$RESIDUALS" --checkpoint-ids "$PPO_41" "$PPO_73" --train-seeds 41 73 --dry-run
```

- `VISION_DATA`와 `CNN`은 각각 `vision-dataset`과 `vision-model`이다. 동결 CNN의 학습 자료 해시가 일치해야 한다.
- `nm-screen-capture`의 동결된 정책 입력은 `actor`이며 결과는 검증용 `vision-decisions`이다. 이를 `DECISIONS`로 사용한다. `STATES`는 동일한 프레임에서 추정과 참조를 생성한 `screen-states`다.
- `PPO_41` 및 `PPO_73`은 시드가 일치하는 `search-model`이다. 정답 관측 대조군은 CNN 잔차를 읽지 않는다. 교란군만 `noise-profile`을 읽는다. 일반 학습과 동결된 검증이 분리된다.
- 새 RGB 수집과 녹화는 Mac에서 Chrome과 허가된 기존 웹 시각 자료를 이용한다. [기존 웹 실험의 로딩 방식](docs/experiments/WEB_512.md)을 따른다. 이 작업에서는 브라우저가 처음 열릴 때만 비공개 SSH로 제공된 화면 리소스를 사용했다. 가중치·로그·게임 자료·시각 자료를 공개 서버나 Git으로 전송하지 않는다. 입력이 없을 때는 화면 작업만 보류한다.

## 일시 중지와 복구

```sh
rt pause "$JOB_ID"
rt status "$JOB_ID"
rt artifacts "$JOB_ID"
rt resume "$JOB_ID"
```

재개 가능한 실행에서만, 상태가 `paused`로 바뀌고 복구용 체크포인트가 등록된 뒤에 재개한다. 중단 명령은 `rt stop "$JOB_ID"`다. 평상시에는 전체 서비스 종료를 사용하지 않는다. 실패 시 `rt logs`와 `rt result`에서 원인을 확인한다. 코드나 입력이 바뀌었다면 기존 체크포인트에 이어 쓴 것으로 기록하지 않는다. 메모리 경고, 지속적인 스왑 증가, 작업별 메모리·디스크 한도, 남은 디스크 30 GiB 및 전역 안전 중지 상태를 확인한다. 안전 중지가 걸린 경우 [복구 절차](docs/MAC_RUNTIME.md)를 따른다.

실행별 경로는 `$SUIKA_RUNTIME/runs/$JOB_ID`이다. `manifest.json`의 해석된 설정, 환경 해시, 입력 출처와 `result.json`의 실제 수치를 함께 보관한다. PPO는 `epochs.jsonl`, `scores.json`, `resource.jsonl`에서 갱신, 검증 및 자원 이력을 살핀다. `actor.weights.pt`는 정책 전용이고 `policy.weights.pt`에는 가치 신경망도 포함된다. 학습을 정확히 재개할 때는 최적화기와 난수 상태를 담은 운영 체크포인트가 필요하다.

### 재개한 PPO 기록 검증

실험용 PPO는 롤아웃 경계의 `latest.pt`와 `resume.json`을 짝지어 쓴다. 재개할 때 요청과 가중치의 체크섬, 설정과 난수 상태, 환경 복원 상태를 검증한다. `epochs.jsonl`과 `training-cycles.jsonl`의 체크포인트 시점 길이와 SHA-256도 확인한다. 마지막 저장 직후 로그만 더 쓰였다면 이전 시도 전체를 `attempts/<시도 번호>/`에 보존하고 검증된 범위까지만 새 로그에 반영한다. 정상 일시 정지는 보존할 꼬리가 없을 수 있다. 저장한 부분이 바뀌거나 짧아졌다면 재개할 수 없다.

완료 뒤 `result.json`의 `resumed`, `decisions`, `epochs`와 각 에포크의 `policy_version`을 대조한다. 종료한 경기와 마지막에 남은 `partial-cycles.json`을 분리한다. 일시 정지한 실행에서는 최종 시도의 경과 시간과 누적 학습 시간을 구분한다.

## 현황 확인

[읽기 전용 현황판](https://suika.mangagaki.net)은 로그인 없이 열 수 있다. 운영 콘솔은 [SSH 접속 절차](docs/DASHBOARD.md)를 유지한다. `rt submit ui-production`이 성공하면 Mac의 운영 콘솔에서 실험 비교, 화면 관측, PPO, 사이클, MCTS와 수집 상태를 확인한다. 표의 빈 값은 측정되지 않은 항목이다. 갱신 지연 시 마지막 수집 시각과 `rt ping`을 먼저 확인한다. TLS 키를 복사하거나 라우팅을 바꿀 필요가 없다.

### 원본 점수와 관측 차이 분석

아래 명령은 저장한 결과를 읽거나 기존 스케줄러에 검증 작업을 제출한다. `*_ID`에는 해당 실행의 `rt artifacts`와 `rt result`에서 확인한 식별자를 넣는다. 모든 권한과 작업 한도는 기존 런타임을 따른다.

```sh
rt experiments resources --runs "$CONTROL_ID" "$TRIAL_ID"
rt experiments ledger --runs "$CONTROL_PPO_ID" "$TRIAL_PPO_ID"
rt experiments run --matrix nm-audit-fixed --dataset-id "$VAL_SCORES_ID"
rt experiments run --matrix nm-web-audit --checkpoint-id "$WEB_TRACES_ID"
rt experiments run --matrix nm-screen-motion --dataset-id "$DECISION_CAMERA_ID" --checkpoint-id "$VISION_MODEL_ID"
rt experiments run --matrix nm-screen-fields --dataset-id "$MOTION_STATES_ID" --checkpoint-ids "$F02_ACTOR_ID" "$F03_ACTOR_ID"
```

- `ledger`는 완료된 실험용 PPO 작업 1∼512개의 등록 자료에서 검증한 학습량과 네 가지 체크포인트 해시를 돌려준다. 기존 512칸과 대기 포함 517개 행동을 구분한다. `complete`에는 복원한 보드에서 종료한 경기도 포함된다. 빈 보드 출발은 `ordinary_games`, 복원 출발은 `restored_games`, 진행 중인 꼬리는 `partial`이다. `valid`는 예산 충족·오류 없음·검증 완주 여부이며 모델 채택은 `select` 결과와 별도로 판정한다. 파일이 바뀌거나 학습과 회계가 맞지 않으면 실패한다. 가중치 파일은 해시만 확인한다.
- `resources`는 종료된 작업별 원자료를 집계한다. 메모리와 디스크 단위는 바이트이며 시간은 초다. CPU는 코어 하나가 100%다. 관측하지 못한 값과 마지막 미완성 줄은 별도로 표시한다. 실행이 끝난 후 계산한 감시 기록 해시와 등록 시 저장한 결과·설정 해시를 구분한다.
- `nm-audit-fixed`는 고정 투하 검증의 `scores`를 읽는다. 대기 학습에는 `nm-audit-wait`를 사용한다. `nm-web-audit`는 실제 브라우저 검증의 `web-traces`에서 투하 가능 시점, 추가로 흐른 틱, 그 사이의 합성과 소거를 복기한다.
- `nm-screen-motion`은 등록한 30판의 관측에서 4장의 공개 화면으로 운동을 추정한다. 명시된 데이터와 모델의 SHA가 다르면 거부한다. `nm-screen-fields`는 같은 화면에서 회전·가속도 입력만 가렸을 때의 행동도 남긴다. 이 명령은 화면 정책에 실험용 정답 상태를 전달하지 않는다.
- 희귀 관측을 다시 만들 때는 `nm-rare-check`, `nm-rare-web`에 일반 웹 학습 데이터의 ID를 준다. 일반 데이터와 후반부 기록의 시드가 겹치지 않아야 한다. `nm-late-smoke`, `nm-late-fit`은 대응하는 수집 결과와 기존 인식 모델을 받는다. `eligible`이 참일 때만 선택된 모델이 등록된다. 재생 입력을 바꾸면 새 실험으로 등록한다.

### 시험 동결

```sh
rt experiments freeze --validation "$VAL100_ID"
```

이 명령은 적격한 시드 41의 일반 검증 100판과 체크포인트 무결성을 검사한 뒤 두 JSON 설정을 출력한다. 후보와 기준선 전부에 대해 `test_locked`와 `stress` 블록을 각각 별도의 이름으로 `measurements`에 추가하고 커밋한다. 검증과 동일한 가중치 ID와 기본 예산으로만 실행한다. 결과를 보고 같은 시험군으로 설정을 바꾸지 않는다.

### 콘솔 확인

운영자가 Mac의 개인 런타임으로 접속해 작업이 비어 있을 때 아래 명령으로 실제 화면을 점검할 수 있다. 로컬 SSH 로그인 모드에서만 동작한다. 일회용 로그인과 로그아웃 이외의 변경은 허용하지 않는다. 캡처는 소유자 전용 `$SUIKA_RUNTIME/console-review-*`에 저장한다. 운영 화면을 공개 폴더에 올리지 않는다.

```sh
PYTHONPATH="$PWD" .venv/bin/python tests/dashboard/local_console.py
```

별도 브라우저 픽스처의 `tests/dashboard/browser.py`는 비어 있는 상태, 정상 데이터, 오래된 데이터, API 오류를 데스크톱과 모바일의 밝은 테마와 어두운 테마에서 각각 확인한다. 운영 데이터와 픽스처 수치는 구분한다.

### 맥에서 현황판 부하 측정

```sh
PYTHONPATH="$PWD" .venv/bin/python tests/dashboard/local_profile.py
```

SSH로 접속할 때 사용하는 로컬 주소에서 한 세션으로 54초 동안 측정한다. 처음 받은 목록의 크기와 이후 변경분, 웹소켓 이벤트 나이, 서버 RSS 및 CPU를 구분한다. 같은 맥의 단조 시계를 사용한다. 집계 수치만 출력하며 브라우저의 화면 그리기와 TLS 전송 비용은 포함하지 않는다. 별도의 작업을 시작하거나 중단하지 않는다. 압력이 정상이 아니거나 안전 중지가 걸리면 종료한다.

### 이전 버전의 PPO 대기열을 유지하며 컨트롤러 전환

기존 학습을 시작한 작업 트리와 가상 환경은 유지하고 새 커밋은 별도의 Git 작업 트리에서 준비한다. 이전 작업의 설정 해시와 새 작업의 사전 검사, 맥의 자원 상태, 원장 백업을 먼저 확인한다. 같은 원장에 컨트롤러는 한 개만 실행한다.

- 신뢰하는 컨트롤러의 LaunchAgent에서 `SUIKA_RUNTIME`은 기존 원장의 절대 경로로 유지한다. `SUIKA_PREVIOUS_PROJECT`에는 기존 작업 트리의 `perception` 절대 경로를 지정한다. 이 설정은 제출 API에서 받지 않는다.
- 현재 커밋과 다른 PPO 요청은 같은 Git 저장소의 등록된 분리 HEAD, 요청의 정확한 커밋, 동일한 `uv.lock`, 전용 파이썬 환경이 확인된 경우에만 이전 작업 트리로 보낸다. 변경 파일 검사와 설정 해시, 빌드, MPS, 디스크, 메모리, 체크포인트 검사를 유지한다. 감시 프로세스와 작업자가 기존 커밋을 다시 확인한다.
- 전환 뒤 `rt ping`, 기존 작업의 PID와 학습량, 큐 순서, 새 작업의 선행 조건을 확인한다. `rt`는 새 작업 트리의 `scripts/mac_runtime.sh`를 사용한다. 이전 커밋에 묶인 작업과 재개할 체크포인트가 모두 끝나면 다음 정비 때 컨트롤러에서 이전 경로를 해제할 수 있다. 컨트롤러를 다시 시작할 때는 현재 설정이 보존된다.
