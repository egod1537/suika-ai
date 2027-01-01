# Classic 공간 전략 실험 v0.1

공간 지표가 높은 판에서 이후 점수와 생존도 좋아지는지, 그 지표를 학습에 넣으면 같은 예산의 점수 정책을 이기는지 검증한다. 첫 번째 질문에는 저장된 장면과 공통 미래를, 두 번째 질문에는 독립적으로 학습한 여러 정책과 같은 시작 시드를 사용한다. 두 결과 모두 원래 게임 점수로 판단한다.

- [공간 전략 실측 결과](STRATEGY_BENCHMARK.md)
- [41칸에서 네 수를 탐색하고 신경망에 가르치기](docs/research/v01/GRID41.md)
- [장기 학습과 단계 판정](LONG_HORIZON.md)
- [고정한 가중치](perception/configs/strategy/spatial_v0_1.json)와 [평가 전 선택 계획](perception/configs/long_horizon/analysis_plan.json)
- [영상 전략 VX01~50](perception/docs/experiments/next/VIDEO_BACKLOG.md)와 [이동헌 전략 LD01~60](perception/docs/experiments/next/LEE_BACKLOG.md)
- [영상 전략별 측정 조건과 결과](perception/docs/experiments/next/SEARCH_CANDIDATES.md)

## 1. 관측과 좌표

[Classic 프로필](perception/configs/experiments/classic.json)은 50 Hz, 11종, 생성 가능한 5종, 위치 512칸, 관측 물체 최대 128개다. 보드 폭은 6.208, 전체 높이는 8.979, 위험선은 7.979, 생성 높이는 8.049다. 물리 좌표는 왼쪽 바닥에서 시작해 오른쪽과 위쪽으로 증가한다. 정규화된 입력을 복원할 때는 전체 높이를 곱하고, 배치 여유를 계산할 때는 바닥부터 위험선까지의 높이 H를 사용한다.

[관측 어댑터](perception/planning/spatial/observation.py)는 유효 마스크, 종류별 반지름, 단위, 범위와 중복 ID를 검사한다. 보정된 이미지에서 위쪽 원점의 y와 수직 속도 부호를 뒤집는다. 실제 화면에서 알아내지 못한 종류와 위치는 유효성을 따로 기록한다. 공개 입력은 떨어뜨릴 과일과 다음 과일까지 사용한다. 동작을 고를 때 시뮬레이터의 객체 ID, 회전각, 미래 발생 순서와 합체 이력을 사용하지 않는다.

주 비교의 동작은 투하 한 번이다. `fixed_hold_ticks=16`은 접촉 등으로 다음 투하가 허용된 뒤 추가로 기다리는 양이다. 실제 물리 틱 수는 따로 센다. 고정 대기 PPO에는 별도 Wait 선택지가 없다. 과거 Drop/Wait 기록은 당시의 명령과 구간별 실제 틱 수를 보존해 재생한다. 64칸 사례는 [별도 프로필](configs/steam-classic.json)로 분리한다.

## 2. 공간 지표

[Python 기준 구현](perception/planning/spatial/evaluator.py)의 `evaluate`는 E와 여섯 성분, 물체별 특징, 접근 경로 및 적용 여부를 돌려준다. [배치 경로](perception/planning/spatial/batch.py)에서는 같은 계산을 [C++ 커널](perception/planning/spatial/_kernel.cpp)로 처리한다. 학습에 쓰는 E는 매칭을 탐욕적으로 정하는 근사치다. 정확한 최대 가중치 매칭은 별도로 비교한다.

| 기호 | 기본 가중치 | 계산 방법 |
|---|---:|---|
| C | 0.20 | 상위 세 종류 중 큰 두 개를 고른다. 두 번째 크기와 같은 과일도 포함한다. 반지름을 뺀 바닥 거리와 가까운 벽까지 거리를 각각 0.18H와 0.12W로 나눠 지수 감쇠시킨 뒤 반지름 제곱 가중 평균을 낸다. |
| P | 0.25 | 같은 종류의 원 표면 간격, 이동 경로의 방해물 수, 두 원 중 높은 노출률로 연결 점수를 만든다. 한 원을 한 쌍에서만 쓰며, 선택된 가중치 합을 두 배 해 물체 수로 나눈다. |
| L | 0.15 | 단계가 하나씩 커지는 방향으로만 연결한다. 0.25 이상인 연결을 2∼4개 쓰는 경로에서 연결 점수의 기하평균에 길이/4를 곱한다. 전체 최댓값과 현재 활성화 가능한 경로를 따로 기록한다. |
| O | 0.15 | 최소 과일, 현재 과일, 다음 과일의 서로 다른 반지름마다 64개 수직선을 쏜다. 남은 깊이 비율과 첫 접촉 높이가 0.75H 이하인 폭 비율의 평균이다. |
| T | 0.10 | 두 단계 이상 큰 이웃이나 벽에 양쪽이 막힌 작은 과일에서 노출과 동종 접근성을 반영해 끼임 정도를 구한다. E에는 1에서 끼임 평균을 뺀 값을 넣는다. |
| Hsafe | 0.15 | 해당 물체들의 최상단과 위험선 사이 여유를 H로 나눈 뒤 0∼1 범위로 제한한다. 위험선을 넘은 정도는 원래 부호가 있는 여유로도 보관한다. |

P와 L의 연결에는 두 반지름 합의 0.75배를 거리 척도로 쓰며 방해물 한 개당 `exp(-1.5)`를 곱한다. 양방향의 원 이동 경로 중 막힘이 적은 쪽을 택한다. 정적 수직선은 굴러간 뒤의 상대나 실제 연쇄를 보장하지 않는다. 같은 종류가 없는 판, 큰 과일이 없는 판 등은 적용 여부를 따로 보며, 빈 판의 높은 O와 Hsafe를 성공으로 세지 않는다.

[전략 설정](perception/planning/spatial/config.py)에서 단독 성분의 가중치 합을 1로 맞춘다. `b3row`는 높이 정렬 감쇠를 더하며, `b2opp`는 좌우에 나뉜 큰 과일 두 개를 평가한다. `b10-fixed-*`는 제거한 성분에 해당하는 크기만큼 전체 보상 강도도 낮아진다. `b10-norm-*`는 나머지를 다시 정규화한다. 기본 B7에는 두 선택 옵션을 넣지 않았다.

## 3. 보상과 정책

원점수 증가량은 이벤트의 점수 합과 일치해야 한다. [보상 모듈](perception/planning/spatial/reward.py)은 rollout을 닫은 뒤 GAE 전에 다음 값을 계산한다.

```text
E(s) = 0.20 C + 0.25 P + 0.15 L + 0.15 O + 0.10 T + 0.15 Hsafe
F(t) = λs × (γ^duration × E(next) − E(current))
r(t) = Δscore / 48 + F(t)
```

실제 실험은 γ=0.995, 결정당 duration=1, 기본 λs=0.2다. 게임오버에서만 다음 잠재값을 0으로 둔다. 시간 및 투하 한도에서는 자동 초기화 직전의 관측으로 부트스트랩한다. 두 수박이 제거되고 계속 플레이할 수 있으면 같은 경기의 다음 상태로 이어 간다. 할인한 보정항 합은 초기와 마지막 잠재값으로 검산한다. 원점수와 별도로 매 결정당 학습 보상의 크기, 부호, 절대값 P95와 점수 대비 비율을 기록한다.

| 군 | 바뀌는 요소 |
|---|---|
| B0, B1 | 기존 점수 정책 재현과 동일 예산에서 새로 학습하는 순수 점수 대조군 |
| B2, B3, B4 | 각각 모서리, 동종 짝, 연쇄 경로 |
| B5, B6, B7 | 열린 공간과 끼임 회피, 위험선 여유, 여섯 성분 전체 |
| B8, B8control | 점수 보상을 유지한다. B8은 전역 6개와 물체별 9개 특징을 추가하고 대조군은 같은 폭에 기초 입력을 복제한다. |
| B9, B10, B11 | 특징과 전체 보상의 결합, 한 성분 제거, 공간 보상만 쓰는 진단 |
| G0, G1 | 같은 최대 64개 위치에서 즉시 점수 또는 점수/48 + 0.2 × E 변화로 선택 |
| M0, M1 | 확률적 탐색 64회, 깊이 3, 폭 8로 맞춘다. M1만 끝 상태의 E를 사용한다. |

구현 여부와 학습 실행 여부는 [실측표](STRATEGY_BENCHMARK.md)에서 구분한다. [탐색](perception/planning/spatial/search.py)은 복원된 복제본에 독립 난수열을 심는다. 실제 게임의 비공개 미래와 분리하고 탐색 전후 원본 관측과 상태 해시를 비교한다. MCTS의 64회 시뮬레이션은 64회 단일 투하보다 많은 물리 연산을 사용하므로 투하 호출, 틱, 실행 시간을 함께 보고한다.

## 4. 저장 상태에서의 검증

[표본 수집](perception/planning/spatial/futures.py)은 원 경기 시드별로 train, val, test를 분리한다. 한 경기에서 초반, 중반, 후반, 가장 위험한 장면 및 실제로 가능한 최고 단계 장면을 저장한다. 희소한 수박 사례는 별도 표본으로 다룬다. 각 루트에서 같은 미래 8개로 5, 20, 50회 투하 뒤를 관찰한다. 점수 정책과 투하 위치 두 곳을 비교하는 단순 탐욕 정책을 분리한다. G0/G1의 64개 후보 실험과도 구별한다.

표본 수집과 공통 후속 수에 쓰는 기존 정책은 `jb7e58de23f39478e-293`이다. 당시 검증 최고 정책이며 가중치 SHA-256은 `2c3ce8ca05db5d97791d566438a983323047d0d5df1319415caa5a8504d291a3`이다. 장기 학습의 S0는 같은 실행을 포함한 세 학습 시드에서 모두 488번째 갱신을 사용한다. [정책별 진단](perception/planning/long_horizon/policy_bank.py)은 각 정책이 첫 투하부터 끝까지 행동을 직접 고른다. 고정한 첫 수의 효과를 비교하는 진단과 구분한다.

쌍별 비교에서는 실제로 다른 행동을 택한 비율과 전체 표본 효과를 함께 본다. 강제로 첫 행동을 바꾼 NEXT 비교는 1, 5, 20회까지 측정한다. 같은 경기의 여러 장면을 개별 독립 표본으로 세지 않는다. [통계 모듈](perception/planning/long_horizon/statistics.py)이 원 경기 단위로 다시 뽑아 신뢰구간을 구한다.

### 공개 NEXT와 사후 진단

- [안전 후보](perception/planning/spatial/safe_audit.py)는 살아남는 수가 있는 판에서 즉시 종료되는 수를 제외해 원래 선택과 비교한다. 안전한 수가 하나도 없으면 따로 집계한다.
- [두 수 탐색](perception/planning/spatial/next_search.py)은 첫 수 16개와 서로 다른 착지 최대 4개에서 공개 NEXT 12개씩을 본다. 총 투하 호출 한도는 64회다. 이후 숨은 과일을 이용해 순위를 매기지 않는다.
- [구간 할당](perception/planning/spatial/interval_proposals.py)은 첫 수 예산 안에서 빠진 첫 접촉 구간에 최대 4칸을 배정한다. [위치·운동·경계 비교](perception/planning/spatial/interval_bench.py)는 고정한 후보 방식과 공통 미래에서만 평가한다.
- [후보 밀도 진단](perception/planning/spatial/density_diagnostic.py)은 개발 표본에 한정한다. 사후에 16개 중 가장 좋은 점수를 골라 얻는 값은 해당 후보 목록이 포함한 기회의 상한이다. 모든 생존 수에 NEXT 12개씩을 넣는 진단은 네 수만 남기는 예산을 초과하므로 별도 표에 둔다.
- [벽 안쪽 후보](perception/planning/spatial/wall_audit.py)는 발견에 쓰인 아홉 경기의 모든 장면을 제외한다. 공개된 동종 과일 두 개가 사과 이상이며 높이 차와 표면 간격이 한 반지름 이내이고 벽 쪽에서 바깥 과일에 닿을 수 있으면, 양 끝을 포함한 여섯 기준점을 유지하면서 중복 후보 한 개를 끝에서 세 칸 안쪽으로 옮긴다. 칸을 바꾸면 이전 수와 새 수를 모두 재생해 투하 전에 있던 두 과일이 합쳐졌는지를 따로 확인한다.
- [과일 계보](perception/planning/spatial/drop_ancestry.py)는 저장 동작을 재생한 뒤 투하물에서 시작한 합체와 그 밖의 합체 점수를 분리한다. 각 이벤트마다 부모 두 개를 소모하고 새 자식을 등록해 최종 재고와 맞춘다. 한 단계 큰 정적 예상 대상이 두 번째 합체 상대였는지도 센다. ID와 각도는 이 사후 검사에서만 읽는다.
- [이동 중심](perception/planning/spatial/moving_centers.py)은 공개 가로 속도 절댓값이 0.5 이상인 동종 과일 중 가장 높은 과일을 찾는다. 4틱 또는 8틱 등속 투영을 각각 한 자리 이내로 예약한다. [후보 진단](perception/planning/spatial/moving_audit.py)은 원래 선택한 네 개 이하의 첫 수를 공통으로 고정해 다음 수를 따로 비교한다.
- [종료 예측 검사](perception/planning/spatial/terminal_rank.py)는 전체 정확도와 실제 종료 중 놓친 비율, 생존으로 예측한 수 중 실제로 종료된 비율을 별도로 보고한다. [두 수 경로](perception/planning/spatial/terminal_pairs.py)는 한 경로만 찾으면 중단한다. 두 수 모두 살아남은 비율을 가능한 경로 수로 해석할 수 없다.

## 5. 더블 수박까지 남은 거리

[단계 기록](perception/planning/spatial/stages.py)은 종류 k의 질량을 2^k로 센다. 합체는 질량을 유지하고 수박 두 개 제거는 2,048을 소모한다. 첫 제거 전 같은 과일 순서에서 같은 투하 수까지 생존했다면 누적 질량도 같다. 질량만 많다는 이유로 배치가 더 낫다고 해석하지 않는다.

여기서 질량은 체리 1개를 단위로 환산한 재료량이다. [엔진](src/classic.cpp)은 구의 반지름에 따라 관성 모멘트를 설정하지만 물리 질량은 종류마다 1로 둔다. 재료량을 충돌 계산의 가중치로 쓰지 않는다.

| 조합 | 필요 질량 |
|---|---:|
| 수박 | 1,024 |
| 수박 + 멜론 | 1,536 |
| 위 조합 + 파인애플 | 1,792 |
| 위 조합 + 복숭아 | 1,920 |
| 위 조합 + 배 | 1,984 |
| 수박 두 개 | 2,048 |

한 번이라도 생성, 마지막 수를 포함한 질량 도달, 다음 결정을 할 수 있는 상태에서 도달, 해당 조합의 실제 동시 보유, 두 수박 제거, 제거 뒤 생존을 구별한다. 같은 투하 안에서 두 번째 수박을 만들어 즉시 제거할 수 있으므로 다음 결정에서 두 수박이 보이는 것만으로 성공을 판정할 수 없다.

질량 도달과 직전 조합 달성을 각각 기준으로 16·32·64회 안에 다음 단계를 달성했는지와 그 시점까지 생존했는지를 기록한다. 알 수 없는 검열 사례는 해당 분모에서 제외한다. [지지 과일 분석](perception/planning/spatial/supports.py)은 멜론·수박 아래 과일이 32회 뒤에도 남는지 추적한다. [예측 진단](perception/planning/spatial/stage_values.py)은 동일 환경 시드의 모든 정책을 같은 폴드에 넣고 8분할로 평가한다. 이 사후 라벨을 PPO에 주입하지 않는다.

[바닥 배치](perception/planning/spatial/floor_clearance.py)와 [큰 과일 이동 경로](perception/planning/spatial/large_routes.py)는 실제 위치와 이상적인 원 두 개의 위치를 구별한다. 두 중심의 거리에서 반지름 합을 뺀 값이 표면 간격이다. 두 과일의 상대 속도를 중심축에 투영해 서로 가까워질 때 양수가 되도록 기록한다. 통로는 두 중심을 잇는 선분 중 과일 표면 사이 구간에 다른 원이 겹치는지로 측정한다. 이 검사는 한쪽으로 굴러가거나 위아래가 뒤집힐 수 있는 다른 경로를 배제하지 않는다. [선별 사례와 별도 실험](docs/research/v01/CASE_STUDY.md)을 함께 참고한다.

## 6. 재현과 점검

저장소 루트에서 `perception`으로 이동한다. [기본 엔진 빌드](README.md#빌드)로 설치한 `merge_sim`이 아래 Python에서 보이는지 확인한다. 실험 중인 Mac 작업 트리에서 패키지를 바꾸지 않는다. Windows의 정적 분석과 Mac의 학습 기록은 각각 원래 빌드에서 상태를 재현한다.

재생 전에 `git ls-files --eol -- configs/experiments/classic.json planning/spatial/futures.py`로 줄바꿈을 확인한다. Windows 수집본의 Classic 설정은 CRLF, Mac 학습본은 LF다. [분석 소스](perception/.gitattributes)와 [공개 자료](docs/research/v01/.gitattributes)는 LF로 보관한다. 원본의 해시가 다르면 해당 실행의 영수증과 빌드를 먼저 확인한다. 안 맞는 이력을 다른 플랫폼의 점수와 합산하지 않는다.

```sh
cd perception
uv sync --frozen --python 3.12 --extra operator --extra audit --extra spatial
uv run --no-sync python -m scripts.build_spatial
uv run --no-sync python -m pytest -q tests/planning/test_spatial_v01.py tests/planning/test_stages.py tests/planning/test_drop_ancestry.py tests/planning/test_interval_proposals.py tests/planning/test_density.py
```

다음 명령은 가상환경의 Python과 검증된 비공개 입력 두 파일 `runtime/spatial/inputs/legacy.pt`, `runtime/spatial/inputs/top-histories.json`을 사용한다. 기존 분석에서 크기나 소스를 바꿀 때는 다른 `--folder`를 지정한다. 단일 파일에서 과거 계산과 새로운 계약을 섞지 않는다.

```sh
python -m planning.spatial.futures collect --count 1000 --workers 1
python -m planning.spatial.futures ppo --count 1000 --workers 1
python -m planning.spatial.futures score-greedy --count 1000 --workers 1
python -m planning.spatial.search_bench branches --count 1000
python -m planning.spatial.analyze ppo --count 1000 --draws 10000
python -m planning.spatial.analyze score-greedy --count 1000 --draws 10000
python -m planning.spatial.analyze branches --count 1000 --draws 10000
python -m planning.spatial.audit_choices --count 64
python -m planning.spatial.safe_audit --count 1000
python -m planning.spatial.audit_intervals --count 1000
python -m planning.spatial.next_bench branches --count 1000
python -m planning.spatial.compare_next branches --count 1000
python -m planning.spatial.next_report
python -m planning.spatial.next_controls --count 1000
python -m planning.spatial.next_decomposition
python -m planning.spatial.interval_bench --count 1000
python -m planning.spatial.interval_bench --count 1000 --report
python -m planning.spatial.kind_bench --count 1000
python -m planning.spatial.reply_bench --count 1000
python -m planning.spatial.proposal_report
python -m planning.spatial.moving_audit dev --count 1000
python -m planning.spatial.density_diagnostic --selected
python -m planning.spatial.density_diagnostic
python -m planning.spatial.wall_audit --count 1000
```

[NEXT의 역할 분리](perception/planning/spatial/next_controls.py)는 원래 16개 첫 수의 순서를 보존한다. `one`은 살 수 있는 첫 수 중 가장 높은 순위를 고른다. 전부 끝나면 원래 순서의 최고점을 쓴다. `live`는 원래 조사한 응답 중 생존 수가 있는 첫 수를 같은 순서로 찾고, 없으면 `one`을 고른다. `next`는 그 응답의 점수까지 반영한다. 숫자 0은 점수만, 1은 공간 평가를 포함한 순위다. `one`의 응답 수는 사후에 집계한다. 이 선택에는 첫 수 16번만 필요하고, `live`와 `next`의 예산은 동일하다. [단계별 차이](perception/planning/spatial/next_decomposition.py)는 후보 목록 변경, 응답 생존 검사, 응답 순위 반영 순으로 집계한다. 각 변화의 평균만 더할 수 있다. 신뢰구간은 비교마다 새로 계산한다.

[같은 점수의 선택을 검증하는 별도 계획](perception/configs/experiments/next_ties.json)은 기존 분석·평가와 겹치지 않는 2,048개 시작 시드에 각각 40·80·120·160수 중 한 수를 미리 배정한다. 그 수까지 기존 PPO로 진행한 뒤 점수만 쓰는 NEXT0로 후보를 한 번 탐색한다. `tie`는 `live`와 `next`가 모두 살 수 있는 응답을 찾았고 첫 투하 점수가 같을 때만 `next`를 택한다. `commit`은 동점으로 선택을 바꾼 경우에 한해 계획한 둘째 수까지 실행한다. 이후 원래 PPO로 끝까지 진행한다.

주 비교는 배정한 수를 포함한 20수 누적 점수의 `tie−live`다. 배정한 수 이전에 끝난 경우 점수차 0으로 포함하며 새 시드로 대체하지 않는다. 전부 끝난 뒤에만 [결과 집계](perception/planning/spatial/tie_report.py)를 실행한다. 짝지은 시작 시드를 10,000회 재표집한 95% 구간의 하한이 0을 넘을 때만 양의 효과로 판정한다. 최종 점수와 동점인 경우만의 비교는 보조 지표다.

```sh
python -m planning.spatial.tie_trials --workers 2
python -m planning.spatial.tie_report
```

[후보 비교](perception/planning/spatial/proposal_report.py)는 같은 시작 상태에서 같은 첫 칸을 고른 방법끼리 8개 미래의 결과가 일치하는지 확인한다. 두 번째 투하는 첫 칸을 결정할 때만 조사한다. 실제 후속 행동은 같은 동결 PPO가 결정한다. 동종 과일의 이동과 벽 반사 후보는 원래 두 번째 투하 목록을 따로 보존해서 진단한다.

다음 절차는 별도 시드 128판의 마지막 투하를 되돌린다. 먼저 512칸 전체에서 원래 과일과 NEXT를 유지하며 추가 대기 0·16·28·55틱의 종료 여부를 검사한다. [한 번만 개입하는 재생](perception/planning/spatial/terminal_followup.py)에서는 각 목록에서 16틱에 살아남는 칸 중 즉시 득점이 가장 높은 칸을 고른다. 동점이면 낮은 칸을 우선하고, 전부 끝나면 원래 행동을 유지한다. 이웃 확인은 양쪽으로 1칸 또는 8칸 떨어진 유효 위치도 검사하며 추가 비용을 센다. 이후 투하는 모두 원 PPO로 원래 생성열에서 끝까지 진행한다. 마지막 실패를 알고 시작한 실험이므로 온라인 배포 성능을 추정하는 데 쓰지 않는다.

```sh
python -m planning.spatial.motion --games 128
python -m planning.spatial.step_cost
python -m planning.spatial.terminal_grid --count 128
python -m planning.spatial.terminal_followup
python -m planning.spatial.moving_audit terminal --count 128
python -m planning.spatial.margin_audit terminal
python -m planning.spatial.coverage_report
```

[단일 투하 지연 측정](perception/planning/spatial/step_cost.py)은 위 128판의 고정 16틱 경로만 읽는다. 첫 판을 준비용으로 한 쌍 더 실행한 후 측정에서 제외한다. 각 판의 행동·결과를 동일하게 유지하고 기본 경로와 보상 추가 경로의 실행 순서를 매 판 뒤집는다. 물리 진행, 반환 관측 생성, 보상 계산을 잰다. 모델 추론과 일치 검사는 시계 밖에서 수행한다. 보고한 Windows 실행은 논리 CPU 0 하나에 고정했다. 부하와 CPU 할당은 [실측 기록](docs/research/v01/step-cost.json)에 보관했다.

분리한 스냅샷 시험 분할은 주요 세 정적 분석에만 최종 `--include-test`로 추가한다. 정책의 최종 시험용 시작 시드와 구별한다. Mac의 별도 수박 도달 자료와 두 정책의 후속 상태를 `runtime/spatial/baseline`에 검증한 뒤 아래 두 명령으로 공개 표를 생성한다. 첫 명령은 수박 도달 표본만, 다음은 일반 표본만 보고한다. 두 표에 공통인 출발 시드와 한쪽에만 있는 시드도 구분한다.

```sh
python -m planning.spatial.static_report --high
python -m planning.spatial.static_report
```

단계별 표는 Mac에서 재생한 기록이 있는 경우에만 만든다. 아래 세 ID는 각각 기존 기록, 파일럿, P3 묶음 순으로 사용한다. [재생 입력 목록](perception/configs/long_horizon/stage_sources.json)과 원본 해시, 경기 수와 단계별 생존 기준을 검사하고 공개 CSV의 해시를 JSON에 남긴다.

```sh
python -m planning.spatial.stage_public jc40c7bc34fd148d4 j3c6ab078e3c2412c j9f0ef349889e4151
python -m pytest -q tests/planning/test_stage_public.py tests/planning/test_next_report.py
```

전체 게임은 다음 순서로 재생한다.

```sh
python -m planning.spatial.search_bench games --count 8
python -m planning.spatial.search_bench games --count 4 --arms m0 m1
python -m planning.spatial.compare_search --games 8 --mcts 4
python -m planning.spatial.next_bench games --count 8
python -m planning.spatial.compare_next games --count 8
python -m planning.spatial.stage_replay search --count 8
python -m planning.spatial.search_report
python -m planning.spatial.one_step_games
python -m planning.spatial.one_step_report
python -m planning.spatial.selected
```

`one_step_games`는 앞에서 사용한 8개의 시작 시드에서 16곳의 첫 수만 판단하는 대조군 두 개를 매 수 다시 계산한다. [기존 NEXT와의 대조](perception/planning/spatial/one_step_games.py)는 두 정책이 처음 달라진 결정까지 모든 공통 판면의 1순위 행동, 예상 점수와 종료 예측을 검사한다. 모든 경기에서 실제 투하를 한 뒤 다음 투하를 다시 결정한다. 같은 16곳에서 응답 단계를 더하는 효과와 64곳 대조군과의 차이를 구분한다.

마지막 명령은 저장소에 포함한 단일 선별 사례만 사용한다. 별도 64칸 연구의 원본 표를 가진 경우 `python -m planning.spatial.drop_ancestry "$SCORES_CSV"`로 계보를 재생한다. 원본 표나 가중치가 없을 때는 해당 표본을 새로 만들었다고 간주하지 않는다.

### 한 수 탐색의 독립 검증

기존 여덟 판에서 같은 16칸을 대상으로 공간 평가를 넣고 뺀 차이를 본 뒤, [비교 규칙과 새 시드 64개](perception/configs/experiments/one_step_confirm.json)를 고정했다. [실행기](perception/planning/spatial/one_step_confirm.py)는 같은 과일과 같은 배치에서 후보를 한 번만 물리적으로 시뮬레이션하고, 경로가 갈라지면 각 정책이 매번 새로 선택한다. 512칸 중 고른 16칸에서 현재 과일을 하나만 투하해 보며, 실제 투하 뒤 추가 대기는 16틱이다. 지금 공개된 NEXT는 그 뒤의 첫 과일이다. 그 다음 과일은 평가에서 가린다.

| 조건 | 생존 가능한 후보가 있으면 그 안에서, 없으면 전체에서 고르는 방식 |
|---|---|
| one0 | 즉시 점수가 가장 높은 곳 |
| tie | 최고 즉시 점수끼리만 비교해 공간 평가가 높은 곳 |
| one1 | 즉시 점수 / 48 + 0.2 × 공간 평가 변화량이 가장 큰 곳 |

나머지 동점에는 공통으로 섞은 첫 후보 순서를 사용한다. 주 비교는 64판의 최종 원점수 평균차 `one1−one0`이다. 동일 시작 시드의 짝을 10,000회 재표집한다. 95% 구간 하한이 양수이고 상대 개선이 5% 이상이며 검열이나 재생 실패가 없을 때만 개선으로 분류한다. `tie`를 포함한 비교는 보조 분석이다. [2,048판의 NEXT 동점 실험](perception/configs/experiments/next_ties.json)은 미리 정한 한 수에서만 공개 NEXT를 실제로 시뮬레이션하는 별도 실험이다.

```sh
python -m planning.spatial.one_step_confirm --workers 4
python -m planning.spatial.one_step_confirm_report
python -m pytest -q tests/planning/test_one_step_confirm.py
```

후속 집계는 64개 시드가 전부 끝난 뒤에만 실행한다. 원래 동작과 생성 순서, 매 수의 원점수, 물리 틱과 최종 재고를 재생해 대조한다. 세 정책의 계산을 한 번에 수행한 시간은 개별 정책을 단독으로 실행한 지연 시간과 구분한다. 수당 물리 호출에는 첫 후보 16개가 모두 들어간다. 실제 수행한 호출 수에는 동일한 결정 경로에서 재사용한 계산을 한 번만 더한다.

### 점수와 남은 과일의 관계

[점수 검산기](perception/planning/spatial/score_balance.py)는 처음에 비어 있는 Classic 판에서 종류 k의 과일 한 개에 계산용 값 V(k)를 붙인다. 두 과일이 합쳐지는 점수를 p(k)라 하면 `2 V(k) = p(k) + V(k+1)`이다. 수박 두 개는 사라지므로 V(11)=0, V(10)=33이다. 따라서 매 수의 **누적 원점수 = 지금까지 떨어뜨린 과일의 V 합 − 현재 남은 과일의 V 합**이다. 투하할 때 첫 합과 둘째 합이 같이 늘고, 합체할 때 둘째 합에서만 실제 점수가 빠진다. 계산은 1/2,048점 단위 정수로 하며 수박 두 개를 제거한 뒤에도 성립한다. V는 미래 기대 점수나 위치의 평가값이 아니다.

같은 생성열에서 같은 횟수만큼 투하했다면 투입분은 같다. 최종 점수차를 투입분의 차이와 남은 재고분의 차이로 분해하면 생존 길이에 따라 받은 과일과 합체에 따른 변환을 함께 확인할 수 있다. 둘은 같은 경기의 결과로 결정되므로 각각을 독립적인 원인으로 해석할 수 없다.

수박 하나를 만들려면 질량 1,024가 필요하다. 다음 결정을 할 수 있는 판에서 **추가 투하 없이 현재 과일만 사용하고 접촉 제약은 무시**한다. 질량은 모두 2의 거듭제곱이므로 큰 과일부터 필요한 만큼 고르면 1,024를 만드는 과일 개수가 최소가 된다. 남은 목표량은 매 단계에서 그보다 작은 단위의 배수이며 큰 과일을 더 작은 단위로 바꾸면 개수가 늘어난다. 과일 m개를 한 개로 합치려면 m−1번의 합체가 필요하다. 이미 수박을 보유한 경우 0회다. 재료가 부족한 경우 이 수치는 정의하지 않는다. 추가로 투하한 과일을 쓸 수 있는 실제 게임의 남은 턴 수를 뜻하지 않는다.

`crossing_need`는 질량 1,024에 처음 도달해 생존한 투하 직후 값이다. `closest_need`는 이후 첫 쌍 제거 전까지 생존한 장면 중 최솟값이다. `pair_frames`는 첫 수박이 생기기 전 멜론 두 개 이상을 실제로 보유하고 다음 결정을 내릴 수 있었던 투하 수다. 같은 투하 안에서 바로 합쳐진 멜론은 이 수에 포함하지 않는다. 첫 수박의 부모 두 개는 개체 ID로 추적한다. `birth_tick−newer_tick`은 둘 중 늦게 생성된 멜론부터 첫 수박까지의 물리 틱 차이다.

정책의 원본 검증 기록을 [공개 표와 대조](perception/planning/long_horizon/inventory_report.py)한 뒤 같은 시작 시드와 학습 시드로 재표집한다. 64칸 원본 재생은 기록을 만든 플랫폼에서만 실행한다. 미리 선별한 성공 사례와 일반 경기, 512칸 탐색은 따로 저장한다.

```sh
python -m planning.long_horizon.inventory_report fresh-p3
python -m planning.spatial.replay_stock selected
python -m planning.spatial.replay_stock study --scores "$SCORES_CSV"
python -m planning.spatial.replay_stock search
python -m pytest -q tests/planning/test_score_balance.py
```

### 둘째 멜론의 생성 시점과 조준 위치

기존 64칸 기록에서 두 멜론의 생성 시점과 첫 수박까지의 간격을 잰 뒤 [검사 대상과 비교 기준](perception/configs/experiments/melon_boundary.json)을 정했다. [재생 검사](perception/planning/spatial/melon_boundary.py)는 12개 방법 × 128개 시작 시드의 과일 생성과 모든 동작을 그대로 따른다.

- `visible`은 첫 수박이 생기기 전 멜론이 하나이고 파인애플이 두 개 이상 보이는 첫 결정이다. 현재 공개된 정보로 식별할 수 있다. 둘째 멜론이 끝내 만들어지지 않는 경우도 남긴다.
- `second`는 둘째 멜론이 실제로 만들어진 투하다. 그 수에 끝나거나 바로 수박이 되는 경우도 포함한다. 결과를 알고 고른 표본이다.
- 같은 수가 두 조건을 만족하면 검사는 한 번만 하고 두 집계에 각각 포함한다. 각 결정에서 저장한 직전 상태로 돌아가 64칸을 한 번씩 시험한다. 원래의 대기 0·28·55틱을 유지한다. 55틱은 종료 시점을 지키도록 16·12·12·15틱으로 나눠 진행한다. 원래 선택은 합체 이벤트와 상태 해시가 일치해야 한다.
- 조준 기준은 기존 멜론의 공개 가로 중심과 가장 가까운 합법 칸이다. 동점이면 번호가 작은 쪽이다. 한 투하 안에서 둘째 멜론이나 수박이 생겼는지, 수박을 만들고 살아남았는지, 방금 투하한 과일의 계보가 실제로 그 단계까지 이어졌는지를 구분한다. 추가 투하나 최종 점수의 개선을 평가하는 실험은 아니다.

[집계 코드](perception/planning/spatial/melon_report.py)는 같은 판면과 같은 대기라면 64칸의 결과가 모두 일치하는지 확인한다. 16자리 16진수의 최하위 비트가 0번, 최상위 비트가 63번 칸이다. 원래 기록의 시드 단위로 재표집한다.

```sh
python -m planning.spatial.melon_boundary "$SCORES_CSV"
python -m planning.spatial.melon_report "$SCORES_CSV"
python -m pytest -q tests/planning/test_melon_boundary.py tests/planning/test_replay_stock.py
```

### 6.1 공간 지표가 실제 합체와 함께 바뀌었는지 확인

P3·P4 단계 평가와 두 번째 보상 비교의 첫 학습 시작 뒤, 5개 시드 공간 비교와 최종 평가 전에 다음 사후 진단을 정했다. 기본 정책 선택과 보상, 가중치, 학습 시드 및 검증 규칙은 바꾸지 않는다. 정상 입력으로 끝까지 검증한 판에서 원래의 실험 쌍만 사용한다.

- B4가 높이려는 연쇄 경로 점수 L과 실제 같은 투하에서 더 이어진 합체 수, B6의 Hsafe와 위험선 여유, B7의 고정 가중치 E와 원점수를 따로 본다. C·P·L·O·T·Hsafe는 모든 군에서 같은 정의를 쓴다. 이전 합체의 자식이 다시 합체하면 한 번의 연장으로 센다. 두 부모가 모두 앞선 합체에서 왔어도 한 건이다. 서로 독립적인 두 합체는 연장이 아니다.
- 쌍별로 둘 다 투하를 시작할 수 있었던 구간을 쓴다. 둘 중 먼저 끝난 투하까지의 직전 관측과 해당 투하 결과를 대응시킨다. 두 번째 과일 이후의 입력까지 미리 공개하지 않는다. 같은 수의 투하에서 생성된 과일의 순서가 양쪽에서 일치하는지 확인한다. 경기별 평균을 같은 비중으로 두고 학습·환경 시드로 10,000회 교차 재표집한다. 이 비교는 누가 먼저 끝나는지에 따라 구간 길이가 정해지므로 인과 효과로 해석하지 않는다.
- 재료량은 투하 전 기준 512 미만, 512~1,023, 1,024~1,535, 1,536 이상으로 나눈다. 단계별로 도달 경기 수와 결정 수, 투하당 평균과 물리 틱 가중 평균을 함께 낸다. 단계 안의 수치는 살아남은 경기에만 해당한다.
- 물체별 기록이 남아 있는 첫 경기의 직전 판면으로만 유형별 매칭 비율을 계산한다. 분모는 같은 종류의 물체 수를 2로 나눈 몫을 각 시점에서 합한 값이다. 분자는 평가기가 매칭한 쌍 수, 그중 직선 경로를 가로막는 물체가 없는 쌍 수를 구분한다. 같은 종류의 실제 합체 횟수는 별도로 센다. 물체 ID가 없는 상태에서 특정 두 과일이 합쳐졌다고 추정하지 않는다.

[행동 집계기](perception/planning/long_horizon/behavior.py)는 공개한 경기 요약과 검증된 리플레이를 대조한다. 마지막 행동의 점수는 별도 열에 남긴다. 해당 열을 빼면 앞서 사용한 마지막 공동 생존 시점의 총점 차이와 일치해야 한다. 아래 명령은 공개된 평가 묶음에 대해서만 실행한다. 공간 전략 비교는 `fresh-spatial`, 최종 평가는 `locked`다.

```sh
python -m planning.long_horizon.behavior fresh-p3
python -m planning.long_horizon.behavior fresh-p4
python -m pytest -q tests/planning/test_behavior.py
```

## 7. 산출물과 변경 이력

[실험 콘솔](perception/docs/DASHBOARD.md)의 공간 전략·장기 PPO 화면은 기존 운영자 인증을 사용한다. 단계별 표본, 고정 검증 곡선, 같은 시드의 점수 차이, 센서 모드, 실제 프레임의 짝·경로·위험선을 표시한다. 파일 경로와 학습 가중치는 API로 내보내지 않는다. 학습·검증 명령과 원장 형식은 [장기 학습 문서](LONG_HORIZON.md)에 정리했다.

| 변경 | 검토할 항목 |
|---|---|
| v0.1 | 기준 평가기와 배치 커널, 보상과 특징 분리, 에피소드 단위 분할, 탐색과 정책 비교 |
| `5ba97d3`, `31afb61` | 선별 사례와 입력 시점, 물체 움직임, 좁은 접촉 경계 진단 |
| `f90ce9f`, `21a7b25` | 조합 보유와 생존 라벨, 같은 호출 예산에서 첫 접촉 구간 비교 |
| `7ed2406`, `394d689` | 운영자 화면의 단계 지표와 환경 시드별 교차 검증 |
| v0.1 사후 분석 | 후보 밀도·포도 중심 민감도와 투하물 계보를 기존 학습에서 분리 |
