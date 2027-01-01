# 41개 위치에서 네 수를 탐색하고 신경망에 가르치기

[실험 설계](../../../perception/configs/experiments/grid41.json) · [학습 설정](../../../perception/configs/experiments/grid41_fit.json) · [교사](../../../perception/scripts/grid41/main.cpp) · [신경망](../../../perception/planning/grid41/actor.py)

이 실험은 세 가지를 구분한다. 먼저 기존 점수 기반 PPO를 512칸에서 41칸으로 줄일 때 얼마나 변하는지 확인한다. 다음으로 같은 처음 두 수를 바탕으로 더 먼 두 수를 내다보는 것이 좋은지 비교한다. 마지막으로 네 수를 탐색한 선택을 배운 신경망이 실제 게임에서는 한 번의 추론만으로 성적을 높일 수 있는지 본다.

## 앞선 맥미니 실험에서 확인한 점

[구간별 원자료](grid-material.csv) · [시드별 대응 비교](grid-exposure.json) · [계산 코드](../../../perception/planning/grid41/previous.py)

기존 맥미니 비교는 시작 시드 128개, 위치 수 2종, 깊이 3종의 768판이다. 추가 대기 28틱에 한 수당 물리 예측은 최대 41회였다. 1수는 41곳을 골고루 보고, 2수는 첫 후보 11곳 중 상위 3곳에서 NEXT를 각각 10곳까지 조사했다. 3수는 첫 수 이후 두 갈래에서 NEXT를 각각 5곳으로 줄이고 남은 예산을 세 번째 과일에 썼다. 탐색 깊이와 후보 수가 함께 달라진 비교다.

| 실제 위치 수 | 1수 평균 | 2수 평균 | 3수 평균 | 2수−1수 [95% 구간] | 판당 늘어난 투하 수 | 그중 1,024 이후 |
|---|---:|---:|---:|---:|---:|---:|
| 41 | 1,988.96 | 2,133.85 | 2,026.20 | +144.89 [+47.78, +242.00] | +12.13 | +12.12 |
| 512 | 2,011.08 | 2,076.23 | 2,120.30 | +65.16 [−42.08, +172.39] | +3.14 | +2.37 |
| 시드별 두 격자 평균 | 2,000.02 | 2,105.04 | 2,073.25 | +105.02 [+30.16, +179.89] | +7.63 | +7.24 |

2수에서 41칸−512칸은 +57.62점 [−47.87, +163.11]이다. 41칸을 시험할 만한 결과지만 실제로 더 낫거나 둘이 동등하다는 판정에는 이르지 못했다. 두 격자에서 늘어난 7.63수 가운데 7.24수 [+1.29, +13.20]가 수박 하나 분량의 재료를 모은 뒤였다. 1,536 이후에는 +2.39수 [+0.54, +4.23]였다. 나중 구간은 앞 구간에 포함된다. 도달하기 전에 끝난 경기도 0수로 집계했다. 재료량은 실제 합체 여부와 구분한다.

기존 보고서와 같은 대응표본 t 구간을 썼으며 파일에 시드 단위 재표집 구간도 남겼다. 재료량별 분해는 사후 분석이다. 실험에서 가장 높았던 41칸 2수의 3,539점 경기는 [선별 사례](CASE_STUDY.md)에 있다. 이 자료는 아래 학생 훈련에 넣지 않는다.

## 위치와 대기

게임 설정은 [Classic 원본](../../../perception/configs/experiments/classic.json)의 `action_bins`만 41로 바꾼 [전용 사본](../../../perception/configs/experiments/classic41.json)이다. 양쪽 끝을 포함해 가로 좌표 0.444부터 5.604까지 간격 0.129로 나눈다. 기존 512칸 중 가장 가까운 41곳을 고를 때와 좌표가 조금 다르다. 512칸으로 제한된 기존 모델 형식과 운영 설정은 유지한다.

고정한 점수 전용 정책은 [D의 마지막 P4](training-runs.json) 세 개다. 이 정책들은 각 좌표를 같은 가중치로 평가한다. 비교 조건은 아래와 같다.

| 조건 | 실제 좌표 | 추가 대기 | 결정 |
|---|---:|---:|---|
| 원본 | 512 | 16틱 | 기존 정책의 최댓값 |
| 41곳만 허용 | 512 중 41 | 16틱 | 0~40의 각 i에 대해 511i/40을 반올림한 칸만 허용 |
| 41칸 전용 | 41 | 16틱 | 같은 가중치로 실제 41개 좌표에 질의 |
| 학생의 기준선 | 41 | 28틱 | 41칸 전용 정책의 대기만 탐색 실험과 일치 |
| 2수 학생, 4수 학생 | 41 | 28틱 | 신경망 한 번, 예측 시뮬레이션 0회 |
| 2수 교사, 4수 교사 | 41 | 28틱 | 매 투하에 탐색을 새로 실행 |

## 어디까지 내다보나

현재 과일과 공개 NEXT를 읽는다. 3번째와 4번째는 각 5가지가 동일 확률이다. 현재 게임에서 어떤 과일이 나올지 확인하는 API는 호출하지 않는다. 원래 판면의 난수와 물리 상태는 실제 투하 때만 진행한다.

| 단계 | 계산 방식 | 한 결정에서 최대 물리 호출 |
|---|---|---:|
| 첫 수 | 모든 위치 | 41 |
| 둘째 수 | 살아남고 평가가 서로 다른 상위 3곳 × NEXT 후보 10곳 | 30 |
| 셋째 수 | 위 세 갈래의 최선 NEXT 뒤에 가능한 과일 5종 × 위치 3곳 | 45 |
| 넷째 수 | 각 셋째 과일의 최선 위치 뒤에 가능한 과일 5종 × 위치 2곳 | 150 |

2수는 최대 71회, 4수는 최대 266회다. 4수에서 마지막 두 과일 조합 25가지를 고려하지만 모든 위치 조합을 전개하지는 않는다. 한 갈래가 종료되면 뒤를 펼치지 않는다. 각 단계에서 가장 높은 평가를 받은 한 경로만 더 깊게 본다. 3번째 과일의 세 후보는 양쪽 벽과 가장 높은 동종 과일의 가로 위치다. 동종이 없으면 중앙을 쓴다. 4번째는 조준 위치와 반대쪽 벽을 본다.

[판면 예측과 평가식](../../../perception/scripts/grid41/forecast.hpp)은 제공받은 AI-study cpu17의 w1을 사용한다. 예측 중에는 보이는 물체를 정지 상태에서 다시 시작한다. 실제 게임은 움직임이 그대로 이어지는 Classic 엔진이다. 이 차이로 예측이 빗나갈 수 있다. 종료와 점수를 잘못 예측한 건수를 별도로 남긴다. 두 번째 평가에서 더 먼 단계의 비중은 70%, 첫 결정에서 후속 평가의 비중은 85%다. 공개한 미래 과일 순서를 모두 시도하는 실험과 구분한다.

## 교사 선택을 신경망으로 옮기는 방법

시드 41882의 빌드 확인 게임은 제외했다. [분할 코드](../../../perception/planning/grid41/design.py)는 학습 384판, 검증 48판, 최종 시험 128판을 별개의 시드로 만든다. 기존 PPO의 시험·검증·전환 확인 및 다른 규칙 비교용 시드와 충돌하는지도 점검한다. Windows에서 기록한 원본을 같은 엔진으로 재생해 매 수 공개 과일 두 개, 행동 전 상태 해시, 점수, 물리 틱, 종료와 최종 해시를 맞춘다.

학습과 검증은 4수 교사가 실제로 도달한 판면이다. 각 판면에서 앞의 두 수까지만 본 선택도 함께 저장한다. 두 학생은 같은 입력, 난수 초기값, 배치 순서로 서로 다른 교사 선택을 학습한다. 이 비교는 4수 교사가 방문한 판면 분포에 한정된다. 최종 시험에서 두 교사는 각자 실제 행동을 실행한다.

- [입력 생성](../../../perception/planning/grid41/dataset.py)은 현재·다음 과일, 노출된 종류, 위치, 높이, 속도, 채움 정도와 원래 점수 정책의 위치별 점수를 사용한다. 시드, 미래 과일, 물체 ID, 비공개 타이머, 투하 이후 정보와 탐색 평가값은 입력에서 제외한다.
- 41개 위치마다 특징 51개를 만든다. 1차원 합성곱 네 블록으로 근처부터 넓은 범위까지 비교한다. 부모 정책의 가중치는 고정한다. 학생은 위치별 평가값과 기존 정책의 점수를 섞는 비중을 배운다.
- [학습기](../../../perception/planning/grid41/fit.py)는 선택한 칸의 교차 엔트로피 75%와 펼친 후보들의 평가 분포 25%를 사용한다. 즉시 평가 분포와 예상 종료 여부를 보조 목표로 둔다. 24회 학습 후 검증 판면에서 실제 교사 선택의 교차 엔트로피가 가장 낮은 시점을 선택한다. 동점이면 먼저 나온 시점으로 정한다. 게임 점수로 시점을 바꾸지 않는다.
- 세 부모마다 두 학생을 고정한 후 같은 128개 시작 시드로 비교한다. 주 비교는 4수 학생과 28틱 부모의 최종 게임 점수차다. 부모와 환경 시드를 교차해 10,000회 재표집한다. 95% 구간 하한 양수, 평균 5% 이상 개선, 검열 없음이 점수 개선 조건이다. 보조 비교의 구간은 여러 검정에 대한 보정을 적용하지 않는다. 3개 학습에서 교사 데이터는 같으므로 자료를 새로 모았을 때의 차이까지 추정하지 않는다.

## 실행

별도 Windows 분석 트리의 `perception`에서 실행한다. PhysX가 포함된 Release 빌드와 같은 버전의 Python 바인딩, 공개 훈련 기록과 해시가 일치하는 D4 부모 가중치가 필요하다. 기존 학습 트리, 운영 큐, 맥미니의 AI-study 전용 도구는 이 실험에서 수정하지 않는다.

```powershell
cmake -S scripts/grid41 -B runtime/spatial/grid41-build -G "Visual Studio 17 2022" -A x64
cmake --build runtime/spatial/grid41-build --target grid41-teacher --config Release --parallel 2
$Teacher = "runtime/spatial/grid41-build/Release/grid41-teacher.exe"
python -m planning.grid41.collect $Teacher --workers 4
python -m planning.grid41.dataset $Teacher
python -m planning.grid41.fit
python -m pytest -q tests/planning/test_grid41.py
```

[수집기](../../../perception/planning/grid41/collect.py)는 중단된 실행을 같은 명령으로 재개한다. 입력과 실행 파일의 해시가 일치하고 재생 검사를 통과한 경기만 재사용한다. 로컬 학습 데이터와 모델은 `runtime/spatial/grid41`에 둔다. 학습은 완료한 에포크에서 재개하며 선택이 끝나면 `students/frozen.json`에 여섯 파일의 해시를 남긴다.

## 평가와 실행 파일 확인

학생을 고정한 후에만 다음 명령을 실행한다. [가중치 목록](../../../perception/planning/grid41/release_fit.py)은 훈련 시드별 검증 최솟값을 다시 계산한다. [평가 코드](../../../perception/planning/grid41/evaluate.py)가 게임 순서와 가중치를 고정하고 [결과 집계](../../../perception/planning/grid41/report.py)가 모든 실제 경로를 재생한다. 같은 시드에서 한쪽이 먼저 종료하면 더 짧은 쪽까지 과일 순서가 일치해야 한다.

```powershell
python -m planning.grid41.release_fit $Teacher
python -m planning.grid41.imitation_audit
python -m planning.grid41.evaluate $Teacher --workers 4
python -m planning.grid41.report $Teacher --workers 4
python -m planning.grid41.forecast_audit $Teacher
python -m planning.grid41.export --archive runtime/spatial/grid41/students.zip
python -m pytest -q tests/planning/test_grid41.py tests/planning/test_grid41_report.py
```

[모방 검사](../../../perception/planning/grid41/imitation_audit.py)는 두 교사가 서로 다른 칸을 선택한 검증 판면에서 학생이 어느 교사를 따르는지 센다. 선택에 이미 쓴 검증 자료이므로 점수 개선은 별도 시험 경기에서 판단한다. [예측 검사](../../../perception/planning/grid41/forecast_audit.py)는 시험 경기에서 실제로 패배한 수 중 몇 수를 놓쳤는지 집계한다. 두 교사가 처음 다른 수를 고를 때까지는 첫 수와 둘째 수의 예측값, 공개 과일, 실제 상태가 동일해야 한다.

가중치 묶음을 풀면 `d2-101041`부터 `d4-101097`까지 여섯 폴더가 있다. `d2`와 `d4`는 무엇을 보고 학습했는지를 가리킨다. [한 판 실행기](../../../perception/planning/grid41/play.py)는 부모 모델이나 탐색 프로그램을 별도로 불러오지 않는다. 다음 예시에서 `$Students`를 압축을 푼 폴더로 바꿔도 된다. 빌드 검사에 사용한 시작 시드가 들어 있으며, 훈련용 파일과 독립된 경로에 결과를 기록한다.

```powershell
$Students = "runtime/spatial/grid41/students"
python -m planning.grid41.play $Students --name d4-101041 --seed 41882 --save runtime/spatial/grid41/demo.json
python -m planning.spatial.replay_frames student41 runtime/spatial/grid41/demo.json.gz --source runtime/spatial/grid41/demo.json
python -m planning.spatial.replay_film runtime/spatial/grid41/demo.mp4 runtime/spatial/grid41/demo.json.gz
```

교사는 `teacher41`, 학생은 `student41`로 재생할 수 있다. [재생 절차](CASE_STUDY.md#경기-영상과-원본-빌드)에 따라 실제로 기록한 호스트에서 행동을 검증한다. 플랫폼이 바뀌어 동일한 경로가 재현되지 않으면 원본 영상과 점수를 섞지 않는다.
