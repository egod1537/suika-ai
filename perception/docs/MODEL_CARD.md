# 화면 인식과 위치 선택 모델

현재 [Classic 웹 화면 실험](experiments/WEB_512.md)은 기존 페이지의 1920×1080 RGB 네 장과 촬영 시각을 입력받는다. 훈련용 라벨은 브라우저와 연동된 독립 환경에서 수집한다. 과일의 종류와 중심, 속도, UI를 추정한 뒤 위치 선택 신경망이 512개 후보를 평가한다. 추론 프로세스에는 시뮬레이터, 탐색 모듈, critic, 라벨 데이터가 없다. 신호가 불확실하면 행동을 보류한다.

입력 화면의 크기, DPR, 조준선 위치, 배율과 UI 배치는 보정한 환경에 한정한다. 정확도 수치는 해당 실험별로 보고한다. 아래 v0.1 문단은 독립 합성 도형 실험부터 사용한 모델 구성의 이력이다. 입력 크기·레이어별 shape·파라미터와 연산량은 [README](../README.md)에 있다.

## 목적 함수

- Heatmap은 각 관측 가능한 중심의 정수 cell을 1로 두고 타입별 Gaussian을 max로 합친다. σ는 입력 픽셀 반지름/12와 0.65 중 큰 값이다. 양성 focal 항은 `−(1−p)² log(p)`, 나머지는 `−(1−y)⁴ p² log(1−p)`다. 전체 합을 max(양성 cell 수, 1)로 나눈다.
- Offset은 stride 4 cell 내부의 두 좌표, radius는 log(r/W), velocity는 (vx,vy)/10, omega는 ω/10이다. 각 head는 유효 성분의 Smooth L1 합을 max(유효 성분 수, 1)로 나눈다. 빈 보드에서는 객체 회귀 손실이 0이다. 한 cell에 중심이 여러 개면 heatmap은 유지하고 해당 cell의 모든 공유 회귀를 제외하며 충돌 수를 집계한다.
- Quality는 정답 대비 subcell offset 오차 제곱합의 음수 지수값을 target으로 쓰는 BCE다. target에는 gradient를 전달하지 않는다. UI는 항목별 CE, 점수의 여섯 자리 CE, drop x의 Smooth L1을 합한다. 결측 라벨은 각 reduction에서 제외한다.
- 기본 가중치는 heatmap 1, offset 1, radius 0.5, velocity 1, omega 0.25, quality 0, UI 1이다. 각속도는 회전 단서가 명시된 profile과 유효한 정답에서만 학습한다. 균일한 도형의 출력은 unknown이다.

## 디코딩과 평가

타입별 3×3 local maximum과 초기 confidence 0.35를 사용한다. 한 cell의 공유 회귀는 가장 높은 타입에 배정한다. 밀집한 같은 클래스의 인접 중심이 소실될 수 있다. Tracker는 타입, 반지름 변화, 실제 Δt, 속도 예측 위치로 gate를 만들고 Hungarian 할당을 수행한다. 같은 타입의 짧은 가림은 최대 0.2초 유지한다. 새로운 타입은 새 track을 얻는다. ID는 실제 entity ID와 독립적이다.

평가는 타입 일치 및 보드 정규화 중심 거리 0.01/0.025/0.05에서 일대일 매칭한다. 오차는 일치한 객체의 성분별 MAE/RMSE이다. 분모가 없는 지표는 null이다. 공개 merge 이벤트 주석이 있는 데이터에서만 merge 직후 추적 실패를 집계한다. score exact에는 unknown도 실패로 포함하며 score MAE는 인식된 점수에 대해 계산한다. [전체 측정값](P0_RESULTS.json)

## 2026-12-28 mock 실행

Windows CPU, seed 41, 72×100 입력, 20 episodes·320 windows. train/val/test는 256/32/32 windows다. 학습률과 decoder 임계값은 예제 설정의 초기값을 사용했다. 실제 화면이나 독립 물리 엔진으로 확보한 학습 데이터는 0개다.

| 측정 | 결과 |
|---|---:|
| 32개 샘플 반복 학습, 24 update 전후 loss | 12.0492 → 4.6664 |
| epoch 1 / 2 validation loss | 5.3671 / 4.3520 |
| epoch 1 / 2 validation F1 @ 0.025 | 0.2449 / 0.3889 |
| test Precision / Recall / F1 @ 0.025 | 0.7879 / 0.5417 / 0.6420 |
| test 작은 객체 recall / 가림 객체 recall | 0.5000 / 0.0000 |
| 중심 MAE / RMSE (72×100 입력 px) | 0.658 / 0.888 |
| radius MAE / 상대 MAE | 0.220 m / 0.518 |
| CNN / tracker 속도 MAE | 4.156 / 0.543 m/s |
| current / next / score exact / state 정확도 | 0 / 0.5 / 0 / 1 |
| current / score unknown 비율 | 1 / 1 |
| confidence ECE / 관측된 ID switch | 0.162 / 0 |

test의 두 episode에서 총 48개 정답 객체 관측 중 26개가 매칭됐다. 상태 라벨은 모두 playing이었고, 회전·실제 합성 상황에 대한 인수 근거가 없다. 훈련 처리량은 epoch별 58.0 및 56.3 windows/s였다. 런타임의 preflight.png는 예측점 확인용이다.

## 단일 프레임 비용

Windows AMD64, CPU 3 threads, FP32, batch 1, warm-up 5회 후 30회. 측정 구간은 메모리에 있는 RGB부터 정책 배열 생성까지다. 캡처 장치 지연은 미측정이다. 입력 크기별로 사용한 체크포인트가 달라 검출 개수와 디코딩 비용도 달라질 수 있다.

| 288×400 baseline 입력 | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ROI / 전처리 | 9.91 | 11.96 | 12.57 |
| 모델 forward | 37.80 | 50.10 | 54.94 |
| Decode / UI | 2.11 | 3.71 | 4.49 |
| Tracking | 0.83 | 1.50 | 1.64 |
| Policy adapter | 0.10 | 0.15 | 0.16 |
| 전체 | 51.14 | 66.29 | 68.31 |

기본 크기의 별도 1-batch 진단 가중치로 18.77 FPS, sampled peak RSS 327.4 MiB를 측정했다. 이 CPU 실행은 33.3ms 목표를 넘었다. compact 가중치(72×100)는 p50/p95/p99 7.36/9.45/10.12ms였다. M4의 MPS 지연과 전체 capture FPS는 미측정이다.

576×800 mock 원본 8프레임의 같은 shard를 5회 저장하고 읽었다. OS 캐시가 따뜻한 Windows 환경에서 무압축 NPZ는 11,077,350 B, 쓰기/읽기 중앙값 6.57/5.43ms였다. 압축 NPZ는 50,204 B, 31.79/7.75ms였다. P0에는 압축 NPZ를 사용한다. 단색 배경 mock의 압축률은 실제 화면의 용량 산정에 사용할 수 없다.
