# 영상 연구의 추가 전략 50개

[후보와 원문 전체](../../../configs/experiments/video_backlog.json) · [이동헌 전략 60개](LEE_BACKLOG.md) · [VX01~03 검증](SEARCH_CANDIDATES.md)

영상 연구 노트 30절에서 받은 AI 영상 35편과 플레이·기술 해설 12편을 연결했다. 영상 47편의 출처 연결 146개를 원문 제목, 근거, 시험 방법, 측정 항목과 함께 보관한다. 같은 해설도 실험 조건에 따라 여러 항목에서 참조한다. 영상마다 다른 물리와 점수는 합산하지 않는다.

**등록 상태**  별도 분석 3개 · 관련 자료 36개 · 계획 11개

별도 분석은 이 목록에서 직접 비교한 경우다. 관련 자료는 이미 있는 일부 조건이나 비교 도구에 연결했다. 계획 항목은 설계에 참고할 코드와 문서를 표시했다. 등록으로 실행한 Mac 작업은 0건이다. LD 항목을 대체하지 않는다.

**우선 검토**  VX01 · VX02 · VX03 · VX10 · VX15 · VX22 · VX37 · VX42 · VX47

1은 재생 기록이나 현재 자료로 안전과 후반 진입의 차이를 판단할 후보, 2는 대조 조건이나 표본을 더 마련할 후보, 3은 학습 방식과 환경을 따로 준비할 후보다. 이 순위는 연구 검토용이며 실행 순서를 바꾸지 않는다.

VX35는 단계별 평가 가중치, VX36은 특정 과일에서 정책 교대, VX37은 희귀 상태에 대한 중간 과제다. VX42에서 실제 41칸과 512칸의 일부를 분리한다. VX03의 세 진입로 비교와 VX42의 전수 조사에는 영상 연구 측의 결과를 별도로 대조한다.

## 조준

| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |
|---|---|---:|---|---|---|
| VX01 | 다음 짝 쪽으로 비켜 맞히기 [1](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=375s) | 1 | 별도 분석 · [aim](../../../../perception/planning/spatial/aim_bench.py) · [vx1](../../../../docs/research/v01/vx01.json) | 31·36·40·42·46 | 16곳의 최고점 동률을 넘는지 두 수의 생존과 목표 합체로 판정 |
| VX02 | 짝의 바깥쪽을 치거나 그대로 두기 [1](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=406s) | 1 | 별도 분석 · [nudge](../../../../perception/planning/spatial/nudge_bench.py) · [vx2](../../../../docs/research/v01/vx02.json) · [시간대조](../../../../docs/research/v01/vx02-time.json) | 14·15·47 | 대기보다 합체가 앞당겨진 장면과 새로 성공한 장면을 새 시드로 확인 |
| VX03 | 체리·딸기·포도의 세 진입로 [1](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=1318s) [2](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=1372s) | 1 | 별도 분석 · [bridge](../../../../perception/planning/spatial/bridge_bench.py) · [vx3](../../../../docs/research/v01/vx03.json) · [새시드](../../../../docs/research/v01/vx03-followup.json) · [contact](../../../../perception/planning/spatial/interval_proposals.py) · [kinds](../../../../perception/planning/spatial/conditional_value.py) | 26·42·43·46 | 새 시드에서 바깥쪽 연쇄 95/189, 포도 쪽 57/189, 기존 정책 98/189. 강제 적용은 보류하고 첫 조준과 둘째 조준을 분리 |
| VX04 | 잠깐 비켜난 과일이 돌아오기 전에 잇기 [1](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=685s) [2](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=704s) | 2 | 관련 자료 · [motion](../../../../perception/planning/spatial/motion.py) · [moving](../../../../perception/planning/spatial/moving_audit.py) | 10·46·47 | 원래 통로가 다시 닫히는 틱까지 NEXT 성공 범위를 측정 |
| VX05 | 작은 받침을 남겨 바닥을 지키기 [1](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=1144s) [2](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=1204s) [3](https://www.youtube.com/watch?v=bnmyUnUEpLU&t=27s) | 2 | 관련 자료 · [supports](../../../../perception/planning/spatial/supports.py) · [floor](../../../../docs/research/v01/floor.json) | 44·45 | 작은 받침을 없앤 뒤 바닥에 더 작은 과일이 들어가는 빈도 측정 |
| VX06 | 한쪽은 크게 키우고 반대쪽은 작업 공간으로 [1](https://www.youtube.com/watch?v=jBe8vcwS7Zk&t=320s) [2](https://www.youtube.com/watch?v=jBe8vcwS7Zk&t=382s) [3](https://www.youtube.com/watch?v=VNHnm3iU6jU&t=34s) [4](https://www.youtube.com/watch?v=ZXCNh16aztY&t=172s) | 3 | 계획 · [B1](../../../../STRATEGY.md) · [floor](../../../../docs/research/v01/floor.json) | 43·44·45 | 큰 과일의 첫 정착 방향을 고정한 뒤 좌우 대칭 검증 |
| VX07 | 막힌 위쪽부터 치우는 전환 [1](https://www.youtube.com/watch?v=jBe8vcwS7Zk&t=176s) [2](https://www.youtube.com/watch?v=jBe8vcwS7Zk&t=198s) [3](https://www.youtube.com/watch?v=VNHnm3iU6jU&t=692s) | 2 | 관련 자료 · [contact](../../../../perception/planning/spatial/interval_proposals.py) · [terminal](../../../../docs/research/v01/terminal.json) | 40·41·50 | 위쪽 합체 후보를 늘릴 조건을 개발 장면에 한정해 비교 |
| VX08 | 예측과 다르게 구르는 즉시 다시 관찰 [1](https://www.youtube.com/watch?v=VNHnm3iU6jU&t=252s) [2](https://www.youtube.com/watch?v=VNHnm3iU6jU&t=314s) [3](https://www.youtube.com/watch?v=ZXCNh16aztY&t=120s) | 2 | 관련 자료 · [ancestry](../../../../perception/planning/spatial/drop_ancestry.py) · [moving](../../../../perception/planning/spatial/moving_audit.py) | 28·36·48 | 예상 첫 상대와 실제 상대가 달라진 경우 재계획 이득 측정 |

## 탐색

| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |
|---|---|---:|---|---|---|
| VX09 | 즉시 합체와 7곳 한 수·두 수 비교 [1](https://www.youtube.com/watch?v=aFi2wNa1cHQ&t=100s) [2](https://www.youtube.com/watch?v=aFi2wNa1cHQ&t=150s) [3](https://www.youtube.com/watch?v=aFi2wNa1cHQ&t=200s) [4](https://www.youtube.com/watch?v=aFi2wNa1cHQ&t=245s) | 2 | 관련 자료 · [next](../../../../perception/planning/spatial/next_search.py) · [search](../../../../perception/planning/spatial/search.py) | 30·51·56 | 7칸의 전수 비교와 같은 호출 수의 두 수 비교를 구별 |
| VX10 | 첫 수와 NEXT의 후보 수를 다르게 배정 [1](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=334s) | 1 | 관련 자료 · [next](../../../../perception/planning/spatial/next_search.py) · [reply](../../../../perception/planning/spatial/reply_proposals.py) | 49·51 | 15×9와 상위 일부만 확장하는 방법의 첫 수 포함 호출 수 고정 |
| VX11 | 전체 투하 후보를 먼저 시험하는 기준 [1](https://www.youtube.com/watch?v=zGEnVLAk7Do&t=245s) [2](https://www.youtube.com/watch?v=fWCL4DRVg_Q&t=41s) | 2 | 관련 자료 · [grid](../../../../perception/planning/spatial/terminal_grid.py) · [terminal](../../../../docs/research/v01/terminal.json) | 04·28·30·49 | 전수 후보와 제한 후보의 누락을 정지·이동 장면별 집계 |
| VX12 | 과일이 보일 때마다 다시 결정하는 트리 탐색 [1](https://www.youtube.com/watch?v=twEAu-zlFsA&t=23s) [2](https://www.youtube.com/watch?v=twEAu-zlFsA&t=59s) | 3 | 관련 자료 · [search](../../../../perception/planning/spatial/search.py) · [next](../../../../perception/planning/spatial/next_search.py) | 28·51·52 | 새 NEXT를 공개한 뒤에만 가지를 재사용해 같은 호출 수로 비교 |
| VX13 | 큰 과일이 움직이는 동안의 최소 간격과 재이탈 [1](https://www.youtube.com/watch?v=zGEnVLAk7Do&t=383s) [2](https://www.youtube.com/watch?v=zGEnVLAk7Do&t=390s) [3](https://www.youtube.com/watch?v=KE8DSnZQ1jA&t=23s) | 2 | 관련 자료 · [motion](../../../../perception/planning/spatial/motion.py) · [routes](../../../../docs/research/v01/routes.json) | 14·47·57 | 접촉 직전의 간격 최솟값과 재이탈을 제거 사건과 분리 |
| VX14 | 이동과 대기, 가로 좌표 직접 지정 구분 [1](https://www.youtube.com/watch?v=xGfSq6Ig7EU&t=278s) [2](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=516s) [3](https://github.com/user-attachments/assets/359e31f6-6d82-46f0-b608-0d26b554bbe9#t=48) | 2 | 관련 자료 · [motion](../../../../perception/planning/spatial/motion.py) · [policy](../../../../perception/docs/experiments/next/POLICY_EXPERIMENTS.md) | 03·30 | 입력 지연을 맞추고 가로 이동 시간과 대기 선택의 효과 분리 |
| VX15 | 입력 가능 시점과 착지 안정 시점 비교 [1](https://github.com/user-attachments/assets/359e31f6-6d82-46f0-b608-0d26b554bbe9#t=107) [2](https://github.com/user-attachments/assets/359e31f6-6d82-46f0-b608-0d26b554bbe9#t=129) [3](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=9s) | 1 | 관련 자료 · [motion](../../../../perception/planning/spatial/motion.py) · [moving](../../../../perception/planning/spatial/moving_audit.py) | 03·10 | 최초 입력 가능·고정 지연·속도 기반 대기의 생존과 틱 비교 |

## 평가 함수

| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |
|---|---|---:|---|---|---|
| VX16 | 판면 평가용 열한 가지 특징 [1](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=235s) [2](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=380s) | 3 | 관련 자료 · [evaluator](../../../../perception/planning/spatial/evaluator.py) · [B7](../../../../STRATEGY.md) | 10·14·35 | 11개 항의 척도와 방향을 고정한 뒤 한 항씩 제외 |
| VX17 | 평가 가중치의 진화와 선읽기 결합 [1](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=129s) [2](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=239s) [3](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=345s) | 3 | 계획 · [evaluator](../../../../perception/planning/spatial/evaluator.py) · [search](../../../../perception/planning/spatial/search.py) | 35·51·54 | 가중치 선택용 시드로 깊이별 학습 후 깊이를 교차 검증 |
| VX18 | 작은 과일을 줄이는 보상과 모서리 배치 분리 [1](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=380s) [2](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=400s) [3](https://www.youtube.com/watch?v=c0aJ5SNNcpw&t=17s) | 2 | 관련 자료 · [pilot](../../../../STRATEGY_BENCHMARK.md) · [floor](../../../../docs/research/v01/floor.json) | 08·42·44 | 작은 과일의 수와 분산을 모서리 보상과 분리 |
| VX19 | 가장 큰 과일부터 실제 접촉한 순서의 길이 [1](https://www.youtube.com/watch?v=QbwgQSwMSGM&t=580s) [2](https://www.youtube.com/watch?v=QbwgQSwMSGM&t=603s) | 2 | 관련 자료 · [evaluator](../../../../perception/planning/spatial/evaluator.py) · [routes](../../../../docs/research/v01/routes.json) | 14·44·45 | 최댓값에 이어진 접촉 사슬만 세어 모서리 지표와 대조 |
| VX20 | 한 단계 커지면 닿는 이웃과 아래 묻힘 [1](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=545s) [2](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=554s) | 2 | 관련 자료 · [evaluator](../../../../perception/planning/spatial/evaluator.py) · [supports](../../../../perception/planning/spatial/supports.py) | 14·42·45 | 성장 가정과 묻힌 과일 제외 조건을 별도로 바꿔 검증 |
| VX21 | 사슬이 완성되어 사라질 때의 점수 [1](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=569s) [2](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=577s) | 2 | 관련 자료 · [ancestry](../../../../perception/planning/spatial/drop_ancestry.py) · [stage](../../../../perception/planning/spatial/stages.py) | 08·35·58 | 사슬이 사라진 원인을 성공 소비와 경로 단절로 구분 |
| VX22 | 큰 과일 사이에 낀 작은 방해물 찾기 [1](https://raw.githubusercontent.com/GaiaChagnon/Suika_AI_Challenge/main/contestants/baseline_lidar/videos/baseline_lidar_20260123_154737_s42.mp4#t=5) [2](https://raw.githubusercontent.com/GaiaChagnon/Suika_AI_Challenge/main/contestants/baseline_lidar/videos/baseline_lidar_20260123_182506_s42.mp4#t=4) [3](https://raw.githubusercontent.com/GaiaChagnon/Suika_AI_Challenge/main/contestants/baseline_lidar/videos/baseline_lidar_20260123_183414_s42.mp4#t=6) [4](https://raw.githubusercontent.com/jasondhan72/suika_rl/main/suika/suika_run.mp4#t=6) [5](https://raw.githubusercontent.com/yikezhang22/RL-Suikagame-agent/main/DQN_FruitMerger-final/ppo_playback.mp4#t=35) [6](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=744s) | 1 | 관련 자료 · [supports](../../../../perception/planning/spatial/supports.py) · [floor](../../../../docs/research/v01/floor.json) | 13·14·42·47 | 큰 짝의 통로를 막는 물체와 제거 가능성이 단순 개수보다 유용한지 확인 |
| VX23 | 합체 횟수만 키우는 편법 막기 [1](https://www.youtube.com/watch?v=eCuq3dWOabQ&t=126s) [2](https://www.youtube.com/watch?v=OiYID2P5Pf4&t=81s) | 3 | 계획 · [reward](../../../../perception/planning/spatial/reward.py) · [stage](../../../../perception/planning/spatial/stages.py) | 08·35 | 합체 빈도와 중간 단계 반복을 원점수 및 수박 도달과 대조 |
| VX24 | 복잡한 보상과 탐색의 조기 쏠림 [1](https://www.youtube.com/watch?v=eCuq3dWOabQ&t=228s) [2](https://www.youtube.com/watch?v=eCuq3dWOabQ&t=340s) [3](https://www.youtube.com/watch?v=eCuq3dWOabQ&t=367s) | 2 | 관련 자료 · [pilot](../../../../STRATEGY_BENCHMARK.md) · [ppo](../../../../LONG_HORIZON.md) | 08·37·39 | 보상 항별 조기 집중을 검증군에서 검사하고 정책 선택 사전 고정 |
| VX25 | 기다리기만 해도 보상이 쌓이는 문제 [1](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=460s) [2](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=475s) | 2 | 관련 자료 · [reward](../../../../perception/planning/spatial/reward.py) · [motion](../../../../perception/planning/spatial/motion.py) | 07·08 | 대기만 계속한 경로의 보상 합과 실제 상태 개선 비교 |
| VX26 | 첫 짝과 다음 짝, 종료 감점의 상호작용 [1](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=483s) [2](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=491s) [3](https://www.youtube.com/watch?v=QbwgQSwMSGM&t=728s) | 2 | 관련 자료 · [next](../../../../perception/planning/spatial/next_search.py) · [safe](../../../../perception/planning/spatial/safe_audit.py) | 08·26·40·50 | 첫 짝·후속 짝·종료 감점의 효과를 생존 필터별로 나누기 |

## 관측

| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |
|---|---|---:|---|---|---|
| VX27 | 물체별 좌표·속도와 조종 위치 입력 [1](https://www.youtube.com/watch?v=xGfSq6Ig7EU&t=294s) [2](https://www.youtube.com/watch?v=xGfSq6Ig7EU&t=302s) [3](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=317s) | 2 | 관련 자료 · [F03](../../../../perception/configs/experiments/next.json) · [A05S](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) | 09·10·15·25 | 좌표와 속도 및 실제 조종 제약을 따로 검증 |
| VX28 | 세로로 훑은 요약과 전체 과일 목록 비교 [1](https://www.youtube.com/watch?v=eCuq3dWOabQ&t=101s) [2](https://www.youtube.com/watch?v=eCuq3dWOabQ&t=118s) [3](https://raw.githubusercontent.com/GaiaChagnon/Suika_AI_Challenge/main/contestants/baseline_lidar/videos/baseline_lidar_20260123_154737_s42.mp4#t=3) [4](https://raw.githubusercontent.com/GaiaChagnon/Suika_AI_Challenge/main/contestants/baseline_lidar/videos/baseline_lidar_20260123_183414_s42.mp4#t=5) | 2 | 관련 자료 · [surface](../../../../perception/planning/policy.py) · [A02S](../../../../perception/docs/experiments/next/surface-20270101.csv) | 09·10·31·32 | 비슷한 표면 아래 구조가 다른 판을 따로 모아 대조 |
| VX29 | 회색 화면과 물체별 상태 비교 [1](https://github.com/user-attachments/assets/359e31f6-6d82-46f0-b608-0d26b554bbe9#t=48) [2](https://github.com/user-attachments/assets/359e31f6-6d82-46f0-b608-0d26b554bbe9#t=143) [3](https://www.youtube.com/watch?v=mF5P22BpY6Y&t=116s) | 3 | 계획 · [sensor](../../../../perception/planning/long_horizon/sensor.py) · [policy](../../../../perception/docs/experiments/next/POLICY_EXPERIMENTS.md) | 09·11·12 | 화면·물체 입력과 누적 프레임 수의 효과를 같은 물리에서 분리 |
| VX30 | 비슷한 색의 오분류를 거친 학습 [1](https://www.youtube.com/watch?v=I4LXF6B28E0&t=383s) [2](https://www.youtube.com/watch?v=I4LXF6B28E0&t=418s) [3](https://www.bilibili.com/video/BV1Tz4y1U7HE/?t=280) [4](https://www.bilibili.com/video/BV1Wy4y1n73E/?t=653) | 2 | 관련 자료 · [sensor](../../../../perception/planning/long_horizon/sensor.py) | 11·12·36 | 실측 혼동 행렬을 평가에 먼저 적용하고 훈련 잡음은 따로 검증 |
| VX31 | 화면보다 큰 충돌 반경과 구르는 거리 보정 [1](https://www.youtube.com/watch?v=I4LXF6B28E0&t=533s) [2](https://www.youtube.com/watch?v=I4LXF6B28E0&t=558s) [3](https://www.youtube.com/watch?v=VPQp1VnFOJA&t=46s) | 3 | 계획 · [sensor](../../../../perception/planning/long_horizon/sensor.py) | 02·03·10·15 | 외부 환경별 충돌 반경과 시간을 측정하고 같은 단위로 변환 |
| VX32 | 다른 열 개수와 구현의 정책 비교 [1](https://www.bilibili.com/video/BV1gN411d7dr/?t=343) [2](https://www.youtube.com/watch?v=mF5P22BpY6Y&t=116s) [3](https://raw.githubusercontent.com/yikezhang22/RL-Suikagame-agent/main/DQN_FruitMerger-final/ppo_playback.mp4#t=35) | 3 | 계획 · [bins](../../../../docs/research/v01/study-next.json) · [ppo](../../../../LONG_HORIZON.md) | 02·07·30·56 | 같은 행동 수에서 알고리즘 비교 후 가로 해상도만 따로 변경 |

## 학습

| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |
|---|---|---:|---|---|---|
| VX33 | 짧은 구간부터 진화 학습을 연장 [1](https://www.youtube.com/watch?v=QbwgQSwMSGM&t=434s) [2](https://www.youtube.com/watch?v=QbwgQSwMSGM&t=440s) [3](https://www.youtube.com/watch?v=c0aJ5SNNcpw&t=22s) | 3 | 계획 · [protocol](../../../../perception/configs/long_horizon/protocol.json) | 06·07·39 | 게임 접두 구간 연장과 다중 시드 진화를 같은 투하 예산에서 비교 |
| VX34 | 판이 여러 개일 때의 시드와 평가 분리 [1](https://www.youtube.com/watch?v=xGfSq6Ig7EU&t=333s) [2](https://www.youtube.com/watch?v=zERB8Jcc1Rk&t=18s) [3](https://www.youtube.com/watch?v=zERB8Jcc1Rk&t=67s) [4](https://www.youtube.com/watch?v=twEAu-zlFsA&t=8s) | 2 | 관련 자료 · [protocol](../../../../perception/configs/long_horizon/protocol.json) · [ledger](../../../../perception/planning/long_horizon/ledger.py) | 01·02·07 | 동시 환경의 난수·재설정·실제 투하와 평가 시드 분리를 감사 |
| VX35 | 평가 가중치의 단계별 확장과 과적합 감시 [1](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=41s) [2](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=50s) [3](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=58s) | 2 | 계획 · [evaluator](../../../../perception/planning/spatial/evaluator.py) · [protocol](../../../../perception/configs/long_horizon/protocol.json) | 07·35·54 | 입력 개수와 탐색 예산을 맞춘 단계별 가중치 비교 |
| VX36 | 복숭아 시점에 후반 전용 정책으로 전환 [1](https://www.youtube.com/watch?v=ojCLkCcXiOQ&t=10s) [2](https://www.youtube.com/watch?v=ojCLkCcXiOQ&t=16s) [3](https://www.youtube.com/watch?v=I9v2IKe5Q3I&t=24s) [4](https://www.youtube.com/watch?v=Bs5vz-jt5mU&t=10s) | 2 | 계획 · [stage](../../../../perception/planning/spatial/stages.py) · [policy](../../../../perception/docs/experiments/next/POLICY_EXPERIMENTS.md) | 07·35·44·57 | 복숭아·멜론·수박에서 후반 정책으로 교대하되 시작 상태 고정 |
| VX37 | 희귀한 제거까지 이어지는 중간 과제 [1](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=67s) [2](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=81s) [3](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=86s) | 1 | 관련 자료 · [stage](../../../../perception/planning/spatial/stages.py) · [high](../../../../docs/research/v01/static-high.json) | 05·55·57 | 수박 이후 전환별 성공과 실패 상태를 모두 수집해 중간 과제 구성 |
| VX38 | 한 쌍을 지운 뒤 다시 쌓는 연습 [1](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=100s) [2](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=108s) [3](https://www.youtube.com/watch?v=yVPGSKbG6c0&t=112s) [4](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=756s) | 3 | 계획 · [cycles](../../../../perception/planning/cycles.py) · [selected](../../../../perception/configs/strategy/selected_case.json) | 01·57·58·59 | 제거 직후 잔여물별 연습 후 처음부터 무재시도 반복 제거 평가 |
| VX39 | 은닉층 크기와 먼 미래 보상 비교 [1](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=657s) [2](https://www.youtube.com/watch?v=Uh8kNTog1q8&t=664s) | 3 | 계획 · [protocol](../../../../perception/configs/long_horizon/protocol.json) · [ppo](../../../../LONG_HORIZON.md) | 07·22·35·54 | 용량과 할인율을 교차하고 투하 수와 시간을 각각 맞춰 비교 |
| VX40 | 첫 수박과 이후 공간을 독립적으로 학습 [1](https://www.youtube.com/watch?v=Fov_fiOKZA4&t=27s) [2](https://www.youtube.com/watch?v=JeIUhzrXZRg&t=31s) [3](https://www.youtube.com/watch?v=Bs5vz-jt5mU&t=14s) [4](https://www.youtube.com/watch?v=I9v2IKe5Q3I&t=24s) | 2 | 관련 자료 · [high](../../../../docs/research/v01/static-high.json) · [floor](../../../../docs/research/v01/floor.json) | 35·44·57 | 첫 수박 아래의 여유와 받침을 맞춘 후속 정책 비교 |

## 평가

| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |
|---|---|---:|---|---|---|
| VX41 | 리셋과 편집 구간을 구별해 장기 플레이 집계 [1](https://www.youtube.com/watch?v=wYOnG1C_sRE&t=138s) [2](https://www.youtube.com/watch?v=KJmh02Hphpo&t=1920s) [3](https://www.youtube.com/watch?v=KJmh02Hphpo&t=4190s) [4](https://www.youtube.com/watch?v=zERB8Jcc1Rk&t=67s) | 2 | 관련 자료 · [cycles](../../../../perception/planning/cycles.py) · [study](../../../../docs/research/v01/study.json) | 01·59 | 편집으로 반복된 구간을 게임 단위로 합쳐 무편집 실행과 구분 |
| VX42 | 한 번 성공한 던지기의 주변도 살펴보기 [1](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=63s) [2](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=650s) | 1 | 관련 자료 · [bins](../../../../docs/research/v01/study-next.json) · [grid](../../../../perception/planning/spatial/terminal_grid.py) · [margin](../../../../docs/research/v01/margins-base.json) | 04·05·36·37·48 | 실제 41칸 전수와 512칸에서 고른 41곳의 생존·인접 여유를 별도 산출 |
| VX43 | 종료 전과 연쇄 종료 뒤를 따로 보기 [1](https://www.youtube.com/watch?v=QcSgcu7kJb0&t=671s) [2](https://www.youtube.com/watch?v=QcSgcu7kJb0&t=1396s) [3](https://www.youtube.com/watch?v=zGEnVLAk7Do&t=390s) | 2 | 관련 자료 · [stage](../../../../perception/planning/spatial/stages.py) · [cycles](../../../../perception/planning/cycles.py) | 02·03·57·58 | 두 번째 수박·제거·다음 투하 생존 시점을 각각 기록 |

## 종반

| ID | 가설과 출처 | 순위 | 상태와 기존 자료 | 관련 LD | 다음 검증 |
|---|---|---:|---|---|---|
| VX44 | 큰 둘을 바닥에 두고 배부터 역으로 만들기 [1](https://www.youtube.com/watch?v=C9ZL4N5hRY4&t=850s) [2](https://www.youtube.com/watch?v=C9ZL4N5hRY4&t=1840s) [3](https://www.youtube.com/watch?v=C9ZL4N5hRY4&t=2960s) [4](https://www.youtube.com/watch?v=Qra8APaYEMw&t=145s) | 2 | 관련 자료 · [routes](../../../../docs/research/v01/routes.json) · [floor](../../../../docs/research/v01/floor.json) | 44·45·57·58 | 좌우를 반전한 배치에서도 낮은 수박과 반대편 멜론 경로 확보 |
| VX45 | 수박이 멜론 위에 있으면 옆의 세로 연쇄 보기 [1](https://www.youtube.com/watch?v=q5iqLPDpUIs&t=2s) [2](https://www.youtube.com/watch?v=q5iqLPDpUIs&t=9s) [3](https://www.youtube.com/watch?v=mPOUI-OAETI&t=1530s) | 2 | 관련 자료 · [routes](../../../../docs/research/v01/routes.json) · [selected](../../../../perception/configs/strategy/selected_case.json) | 44·45·53·57 | 수박이 위에 있는 세로 연쇄를 살려 둔 후보와 가지치기 대조 |
| VX46 | 배 높이와 복숭아 아래 받침의 종류 [1](https://www.youtube.com/watch?v=Qra8APaYEMw&t=302s) [2](https://www.youtube.com/watch?v=Qra8APaYEMw&t=350s) [3](https://www.youtube.com/watch?v=Qra8APaYEMw&t=378s) [4](https://www.youtube.com/watch?v=bnmyUnUEpLU&t=31s) | 2 | 관련 자료 · [supports](../../../../perception/planning/spatial/supports.py) · [floor](../../../../docs/research/v01/floor.json) | 14·45·57 | 질량이 비슷한 판의 배 높이와 받침별로 사과 진입 폭 비교 |
| VX47 | 받침을 없애 움직이는 틈에 NEXT 투하 [1](https://www.youtube.com/watch?v=7r514Gm6qfg&t=11s) [2](https://www.youtube.com/watch?v=6MEdIbf97vw&t=19s) [3](https://www.youtube.com/watch?v=Qra8APaYEMw&t=420s) [4](https://www.youtube.com/watch?v=Qra8APaYEMw&t=433s) | 1 | 관련 자료 · [motion](../../../../perception/planning/spatial/motion.py) · [next](../../../../perception/planning/spatial/next_search.py) | 03·46·49·51 | 받침 제거 뒤 NEXT가 성공하는 시점과 위치를 공동 측정 |
| VX48 | 모서리를 키우기 전 바닥의 소과일 정리 [1](https://www.youtube.com/watch?v=4Fb68Opcuy8&t=510s) [2](https://www.youtube.com/watch?v=JeIUhzrXZRg&t=40s) [3](https://www.youtube.com/watch?v=Bs5vz-jt5mU&t=14s) | 2 | 관련 자료 · [supports](../../../../perception/planning/spatial/supports.py) · [floor](../../../../docs/research/v01/floor.json) | 40·43·44 | 모서리 선택 전후의 소과일 잔류와 접근성을 나누어 측정 |
| VX49 | 모일 짝의 틈에 새 과일을 넣지 않기 [1](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=624s) [2](https://www.youtube.com/watch?v=RrcutMrJMOQ&t=632s) [3](https://www.youtube.com/watch?v=_OhGpVK1v6E&t=17s) | 2 | 관련 자료 · [supports](../../../../perception/planning/spatial/supports.py) · [routes](../../../../docs/research/v01/routes.json) | 14·47·53 | 짝 사이에 새 방해물을 놓은 경로와 받침 제거 경로를 대조 |
| VX50 | 배가 내려앉기 전후의 기회 남기기 [1](https://www.youtube.com/watch?v=Qra8APaYEMw&t=954s) [2](https://www.youtube.com/watch?v=Qra8APaYEMw&t=1399s) | 2 | 관련 자료 · [margin](../../../../docs/research/v01/margins-base.json) · [moving](../../../../perception/planning/spatial/moving_audit.py) | 03·10·36·50 | 실제로 종료하지 않은 판에서 최고 높이와 안정 이후 위험 비교 |

## 조회와 대조

가설 옆 숫자는 출처 시점이다. 관련 LD 열의 숫자는 이동헌 전략 번호다. 각 출처가 보여 준 것과 시험할 가설은 JSON의 서로 다른 필드에 있다.

폴더 `perception`에서 `python -m planning.video_backlog VX03 VX35 VX36 VX37`로 조회한다. `python -m planning.video_backlog --check`로 연결과 표를 확인한다. `--source 경로`를 더하면 원본 전체를 대조한다. 수정 후 `--render`로 표를 다시 만든다.

원본 필드를 키순으로 직렬화한 SHA-256은 `18d3417a5b5169af9cfbdbbe80b79ded1fef62a76637c132f8e80f7d850424e5`이다.
