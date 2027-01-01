# Classic 장기 PPO와 전략 변곡점 실험 v0.1

[실측 결과](LONG_HORIZON_BENCHMARK.md) · [공간 지표와 보상](STRATEGY.md) · [예산과 판정 기준](perception/configs/long_horizon/protocol.json) · [파일럿 후 동결한 비교 계획](perception/configs/long_horizon/analysis_plan.json)

같은 모델을 더 훈련하면 실점수가 오르는지, 공간 보정항이 그 상승을 앞당기는지, 수박 쌍을 제거하고 다음 사이클에서도 살아남는지를 따로 판정한다. 모든 정책 평가는 탐색 없이 공개 관측의 합법적인 투하 위치 중 최댓값을 고른다. 학습 중 얻은 최고점, 고정 시드에서의 가장 좋은 체크포인트, 최종 시험의 평균을 구별한다.

## 1. 기준 정책과 분기

[원본 체크포인트 세 개](perception/configs/long_horizon/parents.json)는 기존 `nm-a00-long`의 마지막 업데이트에서 고정했다. 각자 999,424회 결정(N0)을 거친 모델이다. 원래 검증은 시드당 24판이고 새 고정 검증은 20판이다. 과거 마지막 5회 추세는 과거 패널 안에서만 계산한다. 새 패널은 0번째 체크포인트에서 다시 시작한다. [재현 기록](perception/configs/long_horizon/reproduction.json)은 원본별 명세의 해시를 담는다.

| 군 | 출발점 | 학습 보상 | 같은 조건에서 답하는 질문 |
|---|---|---|---|
| S0 | A의 0번째 정책, 원래 actor 해시 대조 | 학습 없음 | 기존 정책의 새 패널 점수 |
| A | S0의 공유 인코더와 정책, 새 가치 헤드 | 점수 증가량 / 48 | S0에서 더 학습한 효과 |
| B | A와 같은 초기 가중치와 재설정 | A + B7의 보정항 | 같은 사전학습에서 보상 변경 효과 |
| C | 무작위 초기화 | B와 같음 | 사전학습 없이 보정항을 쓴 결과 |
| D | C와 같은 무작위 초기화 | A와 같음 | C에서 보상 변경 효과를 분리하는 대조군 |

41, 73, 97을 사전학습 시드로 쓰고 이어지는 각 네 군의 학습 시드를 각각 101041, 101073, 101097로 묶는다. [분기 모듈](perception/planning/long_horizon/checkpoint_fork.py)은 두 warm-start 군의 가치 헤드와 AdamW 상태를 같은 규칙으로 초기화하고, 환경과 RNG를 새로 시작한다. 이전 rollout은 사용하지 않는다. 초기 모델과 actor 해시, 고정 검증 행동과 점수가 쌍 내에서 일치하는지 다시 확인한다. 보상이 달라지면 정책이 고르는 행동과 그 이후의 경험은 달라질 수 있다.

`actor`와 `full` 재개는 시드 41의 A/B 파일럿에서 비교했다. `full`은 가치망과 옵티마이저 상태까지 유지하는 민감도 실험이다. 주 비교에는 초기화 영향을 양쪽에 똑같이 적용한 `actor` 방식을 사용한다. [중단 복구 검사](perception/planning/long_horizon/exact.py)는 같은 업데이트 경계에서 모델, 옵티마이저, 스케줄러, 카운터, RNG 및 진행 중인 환경을 복구하는 별도 검사다. 환경은 행동 이력을 재생하고 해시를 대조한다. 하드웨어가 다른 실행 간의 비트 일치는 보장하지 않는다.

## 2. 공통 학습 계약

- 규칙과 관측은 [Classic 512](perception/configs/experiments/classic.json), 50 Hz, `F1`, `surface` 헤드, 194,706개 파라미터다. 표준화한 위치·속도와 종류, 현재와 다음 과일을 읽는다. 합체 이력, 객체 ID, 미래 난수열을 정책에 주지 않는다. 한 수마다 다음 투하가 가능해진 뒤 16틱을 더 기다린다. 별도 Wait 행동은 없다.
- 환경 16개에서 각각 128회 결정한 뒤 업데이트한다. 배치당 2,048개를 128개씩 나눠 최대 4회 반복한다. AdamW 학습률은 0.0003, 초기 50회 옵티마이저 업데이트에서 준비 구간을 거치고 N0까지 코사인으로 10%까지 내려간다. P4는 끝 학습률을 유지한다. PPO 클립 0.2, 목표 KL 0.02, 엔트로피 계수 0.01, 가치 손실 계수 0.5, 그래디언트 노름 상한 0.5다.
- 결정 단위 γ=0.995, GAE λ=0.95다. B/C는 `0.2 × (γ E(next) − E(current))`를 더한다. 점수는 상수 48로 나누며 별도 보상 클리핑은 없다. 종료, 시간 제한, 물리 오류와 수박 쌍 제거는 [보상 계약](STRATEGY.md#3-보상과-정책)에 따라 구분한다.
- 에피소드 상한은 200,000회 투하, 400,000회 결정, 물리 20,000,000틱이다. 수박 두 개가 사라지면 살아 있는 같은 경기를 계속한다. 평가의 행정 한도에 도달한 경기는 검열로 기록한다. 게임오버는 첫 제거와 경쟁하는 종료다.

### 예산

| 단계 | 누적 추가 업데이트 구간 수 | 추가 결정·투하 | A/B 총 결정 | C/D 총 결정 |
|---|---:|---:|---:|---:|
| P0 | 0 | 0 | 999,424 | 0 |
| P1 | 49 | 100,352 | 1,099,776 | 100,352 |
| P2 | 244 | 499,712 | 1,499,136 | 499,712 |
| P3 | 488 | 999,424 | 1,998,848 | 999,424 |
| P4 | 976 | 1,998,848 | 2,998,272 | 1,998,848 |

한 행의 구간 수는 rollout 완료 횟수다. 옵티마이저가 파라미터를 바꾼 횟수는 별도로 센다. 같은 추가량에서는 같은 행을 비교한다. 같은 총량에서는 B의 P3와 C의 P4, A의 P3와 D의 P4가 대응한다. 학습률 이력과 초기화가 달라 총량을 맞춰도 사전학습 효과가 모두 분리되지는 않는다.

[예산 검사](perception/experiment_runtime/strategy_budget.py)는 전체 GPU 14시간, 작업 실행 시간 합계 19시간, 20 GB 한도를 적용한다. MPS 훈련기는 한 번에 하나, 물리 워커는 4개, 워커당 스레드는 하나다. 주 훈련 작업당 최대 3,600초와 8천만 틱이다. 이 제한은 에피소드 상한과 별개다. P3에서 자원, 불안정, 새 검증 결과를 점검한 뒤 P4 입력을 고정한다. 자동 연장과 P5·P6은 비활성화했다. 이전 T04의 고정 대기 50틱과 틱 예산을 이 비교에 적용하지 않는다.

## 3. 저장, 복구와 계보

[학습 설정](perception/experiment_runtime/strategy_training.py)과 [평가 설정](perception/experiment_runtime/strategy_evaluation.py)은 기존 작업 큐에 등록된다. [원장](perception/planning/long_horizon/ledger.py)은 업데이트가 끝난 뒤 원본과 다른 파일에 체크포인트 사본을 만들고 해시를 확인한다. P3는 0을 포함한 26개 지점에서 검증한다. 초반은 최대 12개 구간, 이후에는 최대 24개 구간 간격이며 각 단계 경계는 반드시 포함한다. P4를 이어 붙일 때 P3 끝점을 중복해서 세지 않는다.

| 경로 | 직접 확인할 내용 |
|---|---|
| `baseline_manifest.json` | 원본 모델과 환경, 학습 설정, 시드, 과거 검증, 복구 가능한 상태, 워커별 처리량 |
| `run_manifest.json` | 실행 ID와 Git 커밋, 초기화·부모 해시, 보정항 설정, 평가 패널, 카운터와 예산 |
| `checkpoints/step_*/state.pt`, `metadata.json` | 실제 결정 수 단위의 저장점과 상태 해시 |
| `checkpoint_index.json`, `checkpoints.parquet` | 최신·검증 최고·단계별 보존 대상과 진단값, 원점수, 소요 시간 |
| `epochs.jsonl`, `change_points.jsonl` | 모든 학습 구간 진단과 고정 검증의 후보·보류·기각 사유 |
| `training-cycles.jsonl`, `partial-cycles.json` | 훈련 중 끝난 경기와 저장 순간 아직 진행 중인 경기 |
| `eval_episode.parquet`, `decision_metrics.parquet`, `cycle_events.parquet` | 정책 평가에서 경기·결정·사이클별 분모와 시간, 점수, 종료 상태 |
| `replay_index.json`, `robustness.parquet` | 재생 가능한 평가 자료의 색인, 교란 모드별 결과 |
| `guard_history.jsonl`, `resource.jsonl` | 시도별 실제 사용량과 메모리 관측값 |

작업 유형에 따라 해당하는 파일만 생성한다. 최종 학습용 사본과 추론용 actor를 구별한다. [분석용 내보내기](perception/planning/long_horizon/evidence.py)는 승인된 파일만 묶는다. 원본 학습 상태는 운영 호스트에 둔다. 보호 목록에는 초기·단계별 모델과 최고점·첫 제거·변곡점 전후에 필요한 참조가 들어간다. 이 실험은 디스크가 충분한 동안 중간 체크포인트도 보존한다.

## 4. 평가와 변곡점 판정

| 패널 | 모델당 경기 | 용도 |
|---|---:|---|
| VAL_FIXED | 20 | 같은 시작 시드에서 값의 변화와 지속성 관찰 |
| VAL_FRESH 단계 평가 | 50 | P3와 P4에 서로 다른 시드 묶음 사용, 같은 단계에서는 S0 포함 공통 시드 |
| VAL_FRESH 후보 확인 | 100 | 자격이 있는 후보의 직전 기준 모델과 지속성 확인 모델을 같은 새 시드로 평가 |
| TEST_LOCKED | 100 | 최종 모델 목록 동결 후 모델마다 한 번, 총 학습량이 같은 모델과 추가 학습량이 같은 모델 비교 |
| SENSOR | 50 × 7 | 정상 입력·측정 교란·개별 오류 유형·지연별 관측 민감도 |

[패널 생성](perception/planning/long_horizon/protocol.py)은 학습 시드와 독립적이다. [평가](perception/planning/long_horizon/evaluation.py)는 환경 난수열을 학습 상태에서 분리한다. 고정 길이 100·200·500회 지표에 조기 게임오버도 포함한다. 시드와 과일 순서가 같은지, 합체 이벤트와 원점수 합이 일치하는지 [기록 검증](perception/planning/long_horizon/panel_data.py)에서 확인한다.

1. [탐지기](perception/planning/long_horizon/detect.py)는 동일한 시드와 설정의 연속 5점 안에서 평균과 중앙값의 Theil–Sen 기울기를 계산한다. 같은 평가 시드의 전 구간을 함께 1,000회 재표집한다. 10만 결정당 상대 변화의 95% 구간과 추정값이 모두 ±2% 안에 들어온 경우만 정체 기준으로 삼는다. 관측 누락이나 조건 변경 시 창을 새로 시작한다.
2. 기준 대비 중앙값이 20% 이상 오르거나 첫 제거 확률이 15%p 이상 오르면서 평균이 유지되면 상승 속도를 검사한다. 48개 업데이트 구간 안에 충분히 빠르게 상승했는지 구분한다. P90 단독 상승은 선행 신호로 남긴다. 후보 시각은 부등간격을 반영한 직전 관측점부터 첫 상승점까지의 구간이다.
3. 처음을 포함해 3개 관측점 동안 같은 기준을 유지해야 후보 확인 대상으로 보낸다. 군별 최대 2회다. 보정 전 95% 구간과 Bonferroni 보정 97.5% 구간을 함께 낸다. 보정 후 평균차 하한이 0을 넘고 실패·불법 행동이 없어야 확인된다. 지속성 부족과 독립 표본 부족은 각각 기록한다.
4. [단계 판정](perception/planning/long_horizon/stage_gate.py)은 과도한 KL과 비유한 손실, 자원 제한, 최근의 상승, 정체와 검증 불확실성을 구별한다. 두 단계 연속 중앙값과 첫 제거 확률이 실용 기준에 미달하고 새 검증에서도 상대 개선의 구간 상한이 5%보다 작아야 정체를 확정할 수 있다. 마지막 두 체크포인트에서 내린 진행 판단은 독립 검증 결과와 구분한다.

[분석](perception/planning/long_horizon/panels.py)은 동일한 학습 시드끼리 묶은 뒤 공통 평가 시드에 맞춰 차이를 구한다. 학습 시드와 환경 시드를 각각 쌍으로 다시 뽑는 교차 부트스트랩 10,000회를 사용한다. 보조 비교는 탐색적이다. [학습 곡선](perception/planning/long_horizon/curves.py)의 적분은 모든 군에 실제 관측값이 있는 공통 범위에서 직전 관측값을 사용한다. 목표 점수 1,452와 첫 제거율 5%에 도달하지 못한 기록도 남긴다.

새 정책 채택은 평균차의 95% 하한이 양수이고 상대 향상이 5% 이상이며 하위 성능·생존·제거와 자원 조건을 충족하는지 검토한다. 반복 제거 개선이 독립 학습 시드 2개 이상에서 뒷받침되는지도 필요하다. 쌍 제거가 한 번도 없으면 반복 제거의 조건부 확률은 미정이다. 이런 경우 평균만으로 더블 수박 전략을 채택하지 않는다.

## 5. 재현 절차

[엔진 설치](README.md#빌드)와 [분석 환경](STRATEGY.md#6-재현과-점검)을 준비한다. 아래 명령은 `perception` 디렉터리에서 실행한다. macOS 명령은 기존 운영자 서비스와 동일한 비공개 `SUIKA_RUNTIME`을 가리킨다. 원본 아티팩트가 없는 복제본에서는 단위 테스트와 공개 결과를 먼저 확인할 수 있다.

```sh
python -m pytest -q tests/planning/test_long_horizon.py tests/planning/test_curves.py tests/planning/test_panels.py tests/planning/test_stage_gate.py tests/dashboard/test_strategy.py
python -m experiment_runtime --help
```

### 운영 호스트

모든 학습은 등록된 설정과 작업 큐를 통한다. 다음은 첫 번째 짝의 실제 입력 형태다. 같은 실행을 조회할 때는 같은 요청 키를 유지한다. 기존 모델이나 시험 기록을 덮어쓰지 않는다.

```sh
sh scripts/mac_runtime.sh submit nm-lh-a-41 --key lh01-a-41-p3-v1 --seed 101041 --checkpoint-id ad2181dc804bce20c65d0a3c7
sh scripts/mac_runtime.sh submit nm-lh-b-41 --key lh01-b-41-p3-v1 --seed 101041 --checkpoint-id ad2181dc804bce20c65d0a3c7 --after "$JOB_A"
```

`JOB_A`는 직전 명령이 반환한 `job_id`다. C/D에는 `nm-lh-c`와 `nm-lh-d`를 사용하고 같은 학습 시드만 지정한다. 나머지 두 시드도 [부모 목록](perception/configs/long_horizon/parents.json)과 일치시킨다. 공간군 B1과 B7은 같은 조건의 D·C를 재사용한다.

### 분석 호스트

[내보내기](perception/planning/long_horizon/evidence.py)에서 발급받은 묶음과 SHA-256을 확인한다. 다음 명령에서 복수 ID를 담는 변수는 공백으로 구분한 명시적 목록이다. `CORE`는 P3의 12개 훈련 ID, `FRESH3`는 S0 포함 15개 P3 평가 ID다. `TRAIN`은 P3와 실제로 마친 P4 및 공간 보조 훈련을 포함한다.

```sh
python -m planning.long_horizon.evidence unpack "$BUNDLE" "$SHA256"
python -m planning.long_horizon.curves --name p3-core $CORE
python -m planning.spatial.stage_archive core $CORE
python -m planning.long_horizon.freeze stage $CORE
python -m planning.long_horizon.freeze confirmation $CORE
```

기준 모델 목록을 검토해 버전 관리한 후 평가를 제출한다. S0는 A에서 actor가 동일한 0번째 상태, P3는 `nm-lh-stage-3`과 해당 최종 actor를 사용한다. 후보가 있는 경우에만 별도 확인 작업이 필요하다. 다음 두 명령은 평가 증거까지 받은 뒤 실행한다. 확인 작업이 있으면 `stage_gate` 명령 끝에 `--confirmations`와 해당 ID를 더한다.

```sh
python -m planning.long_horizon.panels p3 $FRESH3
python -m planning.long_horizon.stage_gate 3 $FRESH3
```

연장 조건을 충족하면 `python -m planning.long_horizon.freeze extend $CORE`로 P3 끝 상태와 색인을 고정한다. `nm-lh-<군>-<학습 시드>-p4`가 이 목록을 사용한다. 같은 방법으로 `nm-lh-stage-4`와 P4용 S0를 평가하고 판정한다. 각 [고정 목록](perception/planning/long_horizon/freeze.py)은 이미 존재하는 내용과 다르면 쓰기를 중단한다. 파일럿 최고값으로 대체하지 않는다.

최종 시험 전에 `python -m planning.long_horizon.freeze test $TRAIN`으로 대상 목록을 동결한다. P3까지만 실행한 캠페인은 끝에 `--stages 3`을 붙인다. 시험용 설정은 `nm-lh-test-<등록된 이름>`이다. 공통 시험용 작업을 모두 수집한 뒤 `python -m planning.long_horizon.panels final $TEST_IDS`로 집계한다.

### 같은 판에서 행동과 후속 점수 비교

정상 시작 경기의 평가 외에 별도로 [공간 실험](STRATEGY.md)의 저장 상태 1,000개 중 개발용 840개를 재사용한다. 원래 경기 210개에 대해 각 상태마다 같은 8개 생성 순서를 쓰고, 각 정책은 첫 수부터 마지막 수까지 자신의 행동을 결정한다. 첫 수 일치율, 512칸에서 위치 차이, 5·20·50수 뒤 점수와 생존을 비교한다. 한 판의 여러 상태와 한 상태의 8개 미래는 묶어서 취급한다. 분석에서 학습 시드 쌍과 원래 경기를 따로 복원 추출한다. 첫 수만 바꾼 실험과 구분한다.

스냅샷을 수집한 호스트에서 검증된 부모 가중치와 각 단계의 마지막 정책이 필요하다. `CORE`는 위의 P3 ID 목록이고 `P4`는 그 뒤를 이은 12개 훈련 ID다. 같은 묶음을 나눠 실행할 때는 겹치지 않는 정책이나 `--start`와 `--count` 범위를 지정한다. [공개 표 생성기](perception/planning/long_horizon/policy_report.py)가 마지막 정책 해시, 원본 상태, 행동 가능 범위 및 생성 순서를 확인한다. P4 표에는 P3 비교도 포함된다.

```sh
python -m planning.long_horizon.policy_bank $CORE --parents 41 73 97 --count 1000
python -m planning.long_horizon.policy_report 3
python -m planning.long_horizon.policy_bank $P4 --count 1000
python -m planning.long_horizon.policy_report 4
python -m pytest -q tests/planning/test_policy_bank.py tests/planning/test_policy_report.py
```

### 화면 추정과 오차 민감도

[선택 규칙](perception/configs/long_horizon/analysis_plan.json)에 따라 P3의 첫 세 학습 시드와 공통 50판씩을 사용한다. B4·B6·B7의 평균 원점수를 경기별 표에서 재계산한 뒤 가장 높은 군을 B1과 비교한다. 두 정책은 모두 미리 정한 첫 학습 시드 101041의 마지막 업데이트다. B1은 D, B7은 C를 재사용한다. B4·B6은 별도로 훈련한 공간 실험군이다. 프로그램은 [기록된 창과 오차 표본](perception/experiment_runtime/strategy_evaluation.py)의 ID와 해시를 확인한다.

먼저 보조군의 P3 평가 ID 목록인 `EXTRA`까지 합친 뒤 모델 두 개를 확인한다. 이 과정은 최종 시험 결과를 읽지 않는다.

```sh
python -m planning.long_horizon.publish_panels fresh-spatial $FRESH3 $EXTRA
python -m planning.long_horizon.screen_report
```

같은 두 모델에 대해 각각 `nm-lh-screen`과 `nm-lh-sensor`를 제출한다. `--checkpoint-id`는 선택한 훈련 작업의 actor 산출물 ID, `--dataset-id`는 각각 SCREEN과 NOISE의 ID다. 회수한 두 종류의 평가 ID를 아래처럼 사용한다.

```sh
python -m planning.long_horizon.publish_panels sensor $SENSOR
python -m planning.long_horizon.screen_report $SCREEN
python -m pytest -q tests/planning/test_screen_report.py tests/planning/test_publish_panels.py
```

기록된 창은 한 시점의 실제 공개 상태와 CNN 추정 상태에서 결정이 달라지는지 본다. 추정하지 못한 창도 관측 가능 비율의 분모에 남긴다. 위치·종류 오차의 분모는 짝지은 물체 수다. 지연은 추정 상태를 받은 뒤 정책 응답까지의 시간이다. 게임 점수는 별도의 시뮬레이터 평가에서 측정한다. 오류 없는 입력, 측정 오류 결합, 좌표 오차, 누락, 오분류, 물체 상태 1회·2회 결정 지연의 일곱 조건이다. 이때 행동 마스크는 현재 입력을 유지한다.

### 공개 기록 검산

공개 표에는 [원래 3개 모델의 재현 결과](docs/research/v01/baseline.json)와 [파일럿 16개 실행](docs/research/v01/pilot-runs.json), 갱신별 진단값과 환경 시드 순서별 개별 점수가 있다. 원본 학습 상태와 운영자 정보는 제외했다. 49회 구간의 검증 지점은 0, 1, 12, 24, 36, 49다. 파일럿 비교는 마지막 49번째 구간의 공통 검증 20판을 사용한다. 새 학습 시드 간 재현성은 이후 장기 실험에서 확인한다.

```sh
python -m planning.long_horizon.figures pilot
python -m planning.long_horizon.figures study
python -m planning.long_horizon.learning_figures
python -m planning.long_horizon.panel_figures fresh-p3
python -m pytest -q tests/planning/test_public_records.py tests/planning/test_learning_figures.py tests/planning/test_publish_panels.py tests/planning/test_panel_audit.py
```

[평가 검산기](perception/planning/long_horizon/panel_audit.py)는 공개 경기표에서 정책과 학습 시드, 원래 시작 시드, 초기 상태 해시와 관측 순서를 맞춘다. 평균차와 교차 재표집 구간, 투하·틱별 생존 곡선, 단계별 도달 수를 다시 계산한다. `W_live`는 수박을 만들 질량에 도달한 채 생존한 사건이고 `W_achieved`는 수박을 실제로 보유하고 다음 결정을 할 수 있었던 사건이다. `WM`은 수박과 멜론, `WW`는 수박 두 개다. 표의 사건별 차이는 시작한 모든 경기에서 계산한 확률 차이다. 발생이 없을 때 재표집 구간의 양끝이 0이라도 모집단의 확률이 0이라고 추정할 수 없다.

`panel_figures`는 해당 결과가 공개된 단계만 인자로 받는다. 단계별 새 검증은 `fresh-p3`와 `fresh-p4`, 공간 후보를 포함한 P3는 `fresh-spatial`, 최종 시험은 `locked`다. 같은 모델을 다시 평가하지 않고 공개 자료로 표와 그림을 그린다. 게임별 P95만 있는 공개 표에서 전체 투하의 지연을 복원할 수 없으므로 지연 검사는 원본 집계값을 사용한다. 판별 마지막 공통 생존 시점까지의 점수와 이후 점수는 공개 평균차의 합을 검사한다.

[P3 별도 평가](docs/research/v01/fresh-p3.json)의 `models`에 기록된 `job` 15개가 위의 `FRESH3`다. 원본 평가 묶음을 검증해 풀어 둔 분석 호스트에서 `python -m planning.long_horizon.publish_panels fresh-p3 $FRESH3`를 실행하면 경기별 표, 요약과 [단계 판정](docs/research/v01/fresh-p3-gate.json)을 함께 만든다. 같은 환경 시드의 짝을 유지한다. 학습 곡선은 고정 검증 자료를 쓰며 이 별도 평가 점수를 섞지 않는다.

비공개 원본에서 표를 다시 생성하려면 `python -m planning.long_horizon.public_records baseline "$EXACT"`, `python -m planning.long_horizon.public_records pilot $PILOTS`, `python -m planning.long_horizon.public_records training $TRAIN`을 실행한다. 가중치 해시, 원본 기록 해시, 관측과 입력의 일치, 마지막 학습 구간과 평가 시드를 대조한 후 쓴다.

같은 분석 호스트에서 `python -m planning.long_horizon.collection_cost`로 학습 수집 비용을 계산한다. [공개 학습 목록](docs/research/v01/training-runs.json)의 모든 원본 `epochs.jsonl` 해시를 검사한다. 각 구간의 `spatial_s`는 일괄 공간 보상 처리에 사용한 시간이다. 이후의 진단 통계 산출은 제외한다. 원본이 없어도 [비용 표](docs/research/v01/collection-cost.csv)에서 학습 단계와 보상별로 재집계할 수 있다. `python -m pytest -q tests/planning/test_cost_reports.py`가 이 계산과 별도 단일 투하 실험의 쌍별 평균 차이를 검산한다.

### 같은 시간과 투하 수에서 비교

[공통 예산 계산](perception/planning/long_horizon/matched_budget.py)은 공개된 고정 검증 20판의 각 점수 열을 유지한다. 모든 정책과 학습 시드가 실제로 관측된 구간의 교집합을 구해 그 끝에서의 점수와 구간 평균 점수를 나란히 보고한다.

- 추가 예산 비교는 A·B·C·D의 각 단계에서 재개 또는 초기화부터 추가한 결정, 투하, 물리 틱, 경과 시간을 쓴다. 총예산 비교는 기존 사전학습까지 더한 A·B의 P3와 C·D의 P4다. 공간 보상 비교는 공통 시작 모델에서 출발한 B1·B4·B6·B7의 P3를 같은 시드 수로 묶는다.
- X축에서 두 검증 지점 사이에는 직전 관측값을 유지한다. 마지막 공통 시각까지 새 검증이 없었다면 그 직전 점수를 쓰고 시차를 기록한다. 예산 구간이 겹치지 않으면 비교하지 않는다.
- 표의 `score`는 공통 예산 끝에서 마지막으로 관측한 점수다. `auc`는 학습 곡선 아래 넓이를 공통 구간의 길이로 나눈 원점수 평균이다. 학습 시드와 공통 평가 시드의 두 축을 10,000회 재표집한다. 이 구간은 관측한 소요 시간에 조건을 둔다. 시스템 부하가 달라지면 시간축의 값도 달라진다.
- 시작 시점의 정책과 모델 텐서 해시 및 20판의 점수를 대조한다. 작업별 설정을 담은 체크포인트 파일 전체의 해시와 모델 텐서의 해시를 구분한다.

```sh
python -m planning.long_horizon.matched_budget
python -m pytest -q tests/planning/test_matched_budget.py
```

### 자원 사용량 전수 대조

마지막 작업을 포함해 이 실험의 모든 작업이 성공한 시점에 Mac의 동일한 런타임 경로에서 `python -m planning.long_horizon.campaign_cost --snapshot > campaign-host.json`을 실행한다. 읽기 전용 조회로 `nm-lh-`와 `nm-spatial-`의 모든 작업 ID와 파일 크기, 감시기 기록의 경과 시간 합계를 읽는다. 대기 중이거나 검토할 중단이 남은 경우 최종 표를 내지 않는다. 분석 호스트로 파일을 복사한 뒤 `python -m planning.long_horizon.campaign_cost --host campaign-host.json`을 실행한다.

[비용 대조](perception/planning/long_horizon/campaign_cost.py)는 같은 작업마다 검증한 원본 영수증과 감시기 기록을 합산한다. GPU 시간은 작업이 GPU 슬롯을 점유한 시간으로 학습 도중 검증을 포함한다. 전체 작업 시간 합계는 대기 시간을 제외하고, 디스크는 원격 작업 디렉터리의 파일 크기를 합산한다. 분석용 사본에는 복구 체크포인트가 없어 사본의 크기로 대체할 수 없다. 기존 정책의 사전 훈련, Windows 분석과 별도 영상 연구용 CPU 실험은 이 한도의 집계 범위 밖이다.

### 학습 중 각 재료량에 도달한 뒤 실제로 둔 수

종료한 경기 수와 학습에 쓰인 결정 수를 따로 센다. [오프라인 계산기](perception/scripts/classic_mass/main.cpp)는 Classic의 원래 과일 생성 코드를 사용해 기록된 투하 수까지의 재료량과 1,024·1,536·2,048 도달 시점을 구한다. 입력은 봉인된 기록의 경기 시드와 실제 투하 수다. 판의 상태, 정책, 파이썬 바인딩을 수정하지 않으며 투하한 과일 목록이나 미래 과일을 출력하지 않는다. 별도 빌드에 물리 엔진 실행은 필요 없다.

```sh
cmake -S scripts/classic_mass -B runtime/spatial/mass-build
cmake --build runtime/spatial/mass-build --target classic-mass --config Release
python -m planning.long_horizon.training_exposure runtime/spatial/mass-build/classic-mass
python -m pytest -q tests/planning/test_training_exposure.py
```

다중 구성 빌드에서 실행 파일은 `runtime/spatial/mass-build/Release/classic-mass.exe` 등 해당 구성의 출력 경로를 쓴다. [집계기](perception/planning/long_horizon/training_exposure.py)는 P3의 재생 6,264건에서 마지막 투하 전후의 재료량과 세 도달 시점을 대조한다. 제거·대기·오류가 없고 한 결정에 한 번 투하하는 학습 기록만 지원한다. 학습에 쓰이는 관측은 투하 직전이므로 마지막 투하로 조건을 충족하고 패배하면 그 경기에서 해당 조건을 본 결정은 0회다.

`ready`는 최종 투하까지 조건에 도달한 종료 경기, `live`는 조건 도달 뒤 실제 후속 결정이 있었던 종료 경기다. `decisions`와 `rollouts`는 조건을 충족한 상태에서 실행한 결정 수와 그런 관측을 한 번 이상 포함한 2,048결정 묶음 수다. P3와 P4를 걸친 판은 종료한 단계에서 한 경기로 세고, 결정은 해당 결정을 실제로 학습한 단계에서만 센다. 미완료 판에서 이미 실행한 결정도 포함한다. 이전 단계와 이어지는 시드, 환경 슬롯, 경기 번호, 입력 정책의 버전과 전체 점수·물리 틱·투하 수·수박 생성 경기 수를 원장과 대조한다.

## 6. 운영 콘솔

[인증된 콘솔](perception/docs/DASHBOARD.md)의 `#strategy`에서 한 실험과 최대 세 개의 비교 대상을 고른다. 검증 지점, 보상 보정항, PPO 진단, 사이클 성과와 재생 가능한 판을 구분한다. `#strategy/<작업 ID>`는 해당 실험이 이전 목록에 있어도 직접 연다. 재생 비교는 동일 시드의 공통 구간과 실제 합체 시점에 맞춘다. 관측할 수 없는 이벤트나 측정값은 빈칸으로 표시한다.

```sh
cd web
npm ci
npm run build
cd ..
python tests/dashboard/browser_strategy.py
```

브라우저 검사는 Playwright와 설치된 Chromium을 사용한다. 필요하면 `--executable`로 브라우저 경로를 지정한다. 오프라인 브라우저 검사의 가상 시드와 합성 곡선은 실측 자료에 포함되지 않는다.
