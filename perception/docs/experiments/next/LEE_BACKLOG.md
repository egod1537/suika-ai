# 이동헌 영상 기반 학습 후보 60개

[학습 후보 원본](../../../configs/experiments/lee_backlog.json) · [A05S 검증](EDGE_ATTENTION.md) · [공간 실험](../../../../STRATEGY_BENCHMARK.md) · [장기 학습](../../../../LONG_HORIZON_BENCHMARK.md)

LD01부터 LD60까지 단위 실험 45개, 평가·진단 14개, 통합 1개를 등록했다. ID를 누르면 해당 영상 시점으로 이동한다. 전체 제안과 측정 항목은 JSON에 보존했다. 출처는 영상 연구팀의 15개 챕터 정리와 통합 제안이다. 원본 코드나 훈련 결과의 재현을 전제하지 않는다.

**등록 시점의 근거**  계획 22개 · 기존 대조군 7개 · 관련 자료 22개 · 기능 검증 4개 · 별도 분석 5개

기존 대조군은 재사용할 모델을, 관련 자료는 관찰·사례를 뜻한다. 기능 검증은 모델의 동작만 확인했다. 별도 분석은 저장된 판과 탐색 실험에 연결한다. 모든 항목에 다음 검증이 남아 있다. 등록으로 제출된 Mac 작업은 0건이다. 실행 설정과 기존 실험 순서는 유지한다.

배치 습관은 대조가 필요한 가설로 다룬다. 실제 종료와 유일한 생존 수, 확인된 다음 과일, 첫 수박 쌍 제거와 반복 제거를 구분한다. LD60은 단위 비교를 거쳐 단계별로 합칠 계획이다.

## 목표, 규칙과 학습 순서

| ID | 항목 | 역할 | 등록 시점 | 연결 자료 | 다음 검증 |
|---|---|---|---|---|---|
| [LD01](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=12s) | 장기 기록과 평소 성적 | 평가·진단 | 관련 자료 | [pilot](../../../../STRATEGY_BENCHMARK.md) · [ppo](../../../../LONG_HORIZON.md) | 투하 제한별 P90과 최고점에 판수와 중앙값 병기 |
| [LD02](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=27s) | 합체와 종료 규칙 고정 | 평가·진단 | 관련 자료 | [mass](../../../../docs/research/v01/CASE_STUDY.md) · [stage](../../../../perception/planning/spatial/stages.py) | 훈련과 채점 환경의 점수·재료량·제거 사건 일치 확인 |
| [LD03](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=39s) | 위험선과 실제 충돌 | 평가·진단 | 관련 자료 | [terminal](../../../../docs/research/v01/terminal.json) · [margin](../../../../docs/research/v01/margins-base.json) | 같은 판의 입력 허용 직후와 고정 대기 뒤 미탐·오탐 비교 |
| [LD04](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=57s) | 41곳 전수 교사 | 단위 실험 | 관련 자료 | [bins](../../../../docs/research/v01/study-next.json) | 실제 41칸 엔진과 512칸 부분집합의 차이를 먼저 측정 |
| [LD05](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=63s) | 한 자리만 살 수 있는 판 | 단위 실험 | 관련 자료 | [terminal](../../../../docs/research/v01/terminal.json) · [margin](../../../../docs/research/v01/margins-base.json) | 생존 위치가 하나인 경우를 별도 보존하고 교사 학습 비교 |
| [LD06](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=87s) | 간단한 시범으로 시작 | 단위 실험 | 계획 | — | 무작위 초기화와 규칙 시범 초기화의 총 환경 비용 맞추기 |
| [LD07](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=94s) | 자기 플레이와 점수 개선 | 단위 실험 | 계획 | — | 시범 전용과 점수 자기 플레이 추가 조건을 별도 검증 |
| [LD08](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=103s) | 환경 득점 중심 보상 | 단위 실험 | 기존 대조군 | [B1](../../../../STRATEGY.md) · [B7](../../../../STRATEGY.md) | 기존 점수 전용군을 대조로 재사용하고 초기화와 관측 고정 |

## 물체 입력과 관계망

| ID | 항목 | 역할 | 등록 시점 | 연결 자료 | 다음 검증 |
|---|---|---|---|---|---|
| [LD09](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=114s) | 과일 한 개당 한 행 | 단위 실험 | 기존 대조군 | [A00](../../../../perception/configs/experiments/next.json) · [A01](../../../../perception/configs/experiments/next.json) · [A01S](../../../../perception/docs/experiments/next/surface-20270101.csv) | 학습량과 출력부를 맞춰 물체 목록 효과만 비교 |
| [LD10](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=131s) | 위치·움직임·위쪽 빈 공간 | 단위 실험 | 기존 대조군 | [F00](../../../../perception/configs/experiments/next.json) · [F03](../../../../perception/configs/experiments/next.json) · [surface](../../../../perception/planning/policy.py) | 위쪽 빈 공간과 차폐를 따로 제거해 기여도 측정 |
| [LD11](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=136s) | 11종의 학습된 종류 표현 | 단위 실험 | 계획 | — | 종류 번호·원핫·학습 표현의 입력 차원을 통제 |
| [LD12](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=152s) | 종류 정보 의존도 | 평가·진단 | 계획 | — | 추론 교란과 재학습 비교를 별도 표로 공개 |
| [LD13](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=172s) | 모든 과일 쌍을 연결 | 단위 실험 | 기능 검증 | [A05S](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) · [A04S](../../../../perception/docs/experiments/next/surface-20270101.csv) | 같은 어텐션에서 모든 쌍과 최근접 쌍만 바꾸기 |
| [LD14](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=191s) | 방향·거리·표면 간격·동종 | 단위 실험 | 기능 검증 | [A05S](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) · [A05C](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) | 거리 단위와 방향 검산 후 동일 크기의 상수 대조와 비교 |
| [LD15](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=200s) | 간격과 속도 제거 비교 | 평가·진단 | 기능 검증 | [A05D](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) · [F03](../../../../perception/configs/experiments/next.json) | 속도 제거와 이중 제거 조건 추가 후 움직임별 비교 |
| [LD16](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=232s) | 층별 이웃 정보 판독 | 평가·진단 | 계획 | — | 동결 모델 층별 이웃·받침 판독 정확도를 독립 판에서 측정 |
| [LD17](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=256s) | 과일 간 QKV 자기 어텐션 | 단위 실험 | 기존 대조군 | [A01S](../../../../perception/docs/experiments/next/surface-20270101.csv) · [A02S](../../../../perception/docs/experiments/next/surface-20270101.csv) · [A05S](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) | 규모와 시드를 맞춘 세 인코더의 별도 성능 비교 |
| [LD18](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=282s) | 관계에 따라 주목할 상대 조정 | 단위 실험 | 기능 검증 | [A02S](../../../../perception/docs/experiments/next/surface-20270101.csv) · [A05S](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) · [A05C](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) · [A05D](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) | 동일 초기 출력 검산 후 독립 학습과 점수 평가 필요 |
| [LD19](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=290s) | 관계에 따라 전달량 조정 | 단위 실험 | 계획 | — | 전달량의 초기 배율 1 확인 후 LD18과 비교 |
| [LD20](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=322s) | 여덟 헤드와 역할 분담 | 단위 실험 | 계획 | — | 은닉 폭을 고정한 4·8헤드의 관계별 집중도 비교 |
| [LD21](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=356s) | 과일과 관계를 함께 갱신 | 단위 실험 | 계획 | — | 두 끝 노드로 관계를 갱신한 조건과 고정 관계 비교 |
| [LD22](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=373s) | 여섯 층을 통한 다단계 전달 | 단위 실험 | 계획 | — | 2·4·6층의 너비 고정 비교와 비용 고정 비교 분리 |
| [LD23](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=381s) | 판 전체 전용 토큰 | 단위 실험 | 기존 대조군 | [A02S](../../../../perception/docs/experiments/next/surface-20270101.csv) · [A05S](../../../../perception/docs/experiments/next/EDGE_ATTENTION.md) | 전역 토큰만 빼고 평균·최대 집계와 대조 |
| [LD24](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=387s) | 층별 정보 전달 차단 | 평가·진단 | 계획 | — | 층별 잔차 경로를 유지하면서 어텐션만 한 층씩 차단 |

## 입력 결합, 위치 선택과 가치

| ID | 항목 | 역할 | 등록 시점 | 연결 자료 | 다음 검증 |
|---|---|---|---|---|---|
| [LD25](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=407s) | 판 인코딩 후 현재·다음 과일 결합 | 단위 실험 | 계획 | — | 전역·파생 특징의 종류 누출을 검사한 후 후반 결합 비교 |
| [LD26](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=417s) | 현재 짝과 NEXT 짝 구분 | 단위 실험 | 계획 | — | 현재와 다음 과일이 같아 두 비트가 함께 켜질 때 검산 |
| [LD27](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=425s) | 입력 과일에 따라 판 표현 조정 | 단위 실험 | 계획 | — | 연결 대비 배율 단독 효과부터 비교 |
| [LD28](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=431s) | 판 표현 재사용 | 단위 실험 | 계획 | — | 다섯 종류 일괄 채점과 개별 재계산의 출력·지연 비교 |
| [LD29](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=448s) | NEXT 반사실 검사 | 평가·진단 | 관련 자료 | [kinds](../../../../perception/planning/spatial/conditional_value.py) | 현재 판을 고정한 NEXT 교체와 세 번째 종류 분기를 구별 |
| [LD30](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=453s) | 41개 위치를 한 번에 비교 | 단위 실험 | 관련 자료 | [bins](../../../../docs/research/v01/study-next.json) | 동일 비용의 위치 출력 모델로 재비교 |
| [LD31](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=462s) | 첫 접촉 과일의 표현 가져오기 | 단위 실험 | 관련 자료 | [contact](../../../../perception/planning/spatial/interval_proposals.py) | 대상 물체 벡터를 연결하고 바닥 표지를 분리 |
| [LD32](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=468s) | 위치에서 판 전체 다시 읽기 | 단위 실험 | 기존 대조군 | [A03](../../../../perception/configs/experiments/next.json) · [A03S](../../../../perception/docs/experiments/next/surface-20270101.csv) | 첫 접촉 정보를 포함하는 위치 쿼리 추가 |
| [LD33](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=470s) | 이웃 위치끼리 비교 | 단위 실험 | 계획 | — | 실제 위치 간격을 사용하고 양쪽 끝 연결 방지 검사 |
| [LD34](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=476s) | 선택 확률과 즉사 위험 분리 | 단위 실험 | 관련 자료 | [terminal](../../../../docs/research/v01/terminal.json) | 조사한 위치만으로 위험 출력 학습 후 미탐과 보정 오차 검증 |
| [LD35](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=484s) | 앞으로 얻을 점수 예측 | 단위 실험 | 기존 대조군 | [ppo](../../../../LONG_HORIZON.md) | 원점수 잔여량과 잠재 보상 가치 분리 및 중도 검열 처리 |
| [LD36](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=493s) | 한 칸 차이의 접촉 대상 | 평가·진단 | 관련 자료 | [boundary](../../../../perception/planning/spatial/boundary.py) · [contact](../../../../perception/planning/spatial/interval_proposals.py) | 경계 후보를 남긴 경우의 생존 누락과 비용 측정 |
| [LD37](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=509s) | 선호도와 생존 확률의 차이 | 평가·진단 | 관련 자료 | [terminal](../../../../docs/research/v01/terminal.json) | 정책 선호도와 생존 빈도를 동일 위치별로 비교 |
| [LD38](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=521s) | 중간층에서 조기 결정해 보기 | 평가·진단 | 계획 | — | 중간층 순위로 유일하게 안전한 수가 빠지는지 검증 |

## 배치 습관과 대조

| ID | 항목 | 역할 | 등록 시점 | 연결 자료 | 다음 검증 |
|---|---|---|---|---|---|
| [LD39](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=559s) | 무작위 위치와 행동 습관 비교 | 평가·진단 | 계획 | — | 판·종류·합법 위치를 일치시킨 균등 선택 대조 구성 |
| [LD40](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=565s) | 바로 붙일지 미룰지 | 단위 실험 | 관련 자료 | [ancestry](../../../../perception/planning/spatial/drop_ancestry.py) | 즉시 합체를 강제한 경우와 자유 선택 비교 |
| [LD41](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=572s) | 판이 높을수록 직접 합체 | 단위 실험 | 관련 자료 | [ancestry](../../../../perception/planning/spatial/drop_ancestry.py) · [stage](../../../../perception/planning/spatial/stages.py) | 높이 구간별 직접 합체 후보 확보 효과 측정 |
| [LD42](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=578s) | 짝이 없으면 한 단계 큰 과일 위 | 단위 실험 | 관련 자료 | [contact](../../../../perception/planning/spatial/interval_proposals.py) · [ancestry](../../../../perception/planning/spatial/drop_ancestry.py) | 한 단계 큰 대상의 중심·가장자리를 실제 연쇄와 연결 |
| [LD43](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=586s) | 작은 과일은 벽 쪽, 감은 더 분산 | 단위 실험 | 관련 자료 | [study](../../../../docs/research/v01/study.json) | 종류별 벽 분포와 일괄 모서리 보상의 효과 분리 |
| [LD44](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=598s) | 수박을 한쪽에 키우기 | 단위 실험 | 관련 자료 | [routes](../../../../docs/research/v01/routes.json) | 좌우 반전과 판별 유리한 쪽 선택 비교 |
| [LD45](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=604s) | 복숭아와 파인애플을 양쪽에 분배 | 단위 실험 | 관련 자료 | [routes](../../../../docs/research/v01/routes.json) · [floor](../../../../docs/research/v01/floor.json) | 멜론 이후 남은 공간을 양쪽 분배별로 측정 |
| [LD46](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=611s) | 직접 맞히지 않고 굴려 합치기 | 단위 실험 | 관련 자료 | [ancestry](../../../../perception/planning/spatial/drop_ancestry.py) | 첫 접촉 이후 이동 거리와 실제 합체 상대 추적 |
| [LD47](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=615s) | 다른 과일을 밀어 간접 합체 | 단위 실험 | 별도 분석 | [VX02](../../../../perception/docs/experiments/next/SEARCH_CANDIDATES.md) · [wall](../../../../perception/planning/spatial/wall_audit.py) · [ancestry](../../../../perception/planning/spatial/drop_ancestry.py) | 큰 짝의 접근 속도와 간격을 맞추고 먼 곳 투하와 직접 비교 |

## 위험 검증, 탐색과 재학습

| ID | 항목 | 역할 | 등록 시점 | 연결 자료 | 다음 검증 |
|---|---|---|---|---|---|
| [LD48](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=647s) | 위험을 낮게 본 실패 수집 | 단위 실험 | 관련 자료 | [terminal](../../../../docs/research/v01/terminal.json) · [pairs](../../../../perception/planning/spatial/terminal_pairs.py) | 같은 판의 실제 생존 대안과 위험 과소평가 수를 묶어 재학습 |
| [LD49](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=670s) | 실행 전 가상 투하 | 단위 실험 | 별도 분석 | [search](../../../../perception/planning/spatial/search.py) · [safe](../../../../perception/planning/spatial/safe_audit.py) | 가상 투하의 예측 오차를 위치·속도별로 분리 |
| [LD50](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=686s) | 바로 끝나는 수 거르기 | 단위 실험 | 별도 분석 | [safe](../../../../perception/planning/spatial/safe_audit.py) · [terminal](../../../../docs/research/v01/terminal.json) | 전부 실패와 후보 누락을 구분해 안전 필터 평가 |
| [LD51](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=688s) | 유망한 가지의 최대 세 수 앞읽기 | 단위 실험 | 별도 분석 | [next](../../../../perception/planning/spatial/next_search.py) · [bins](../../../../docs/research/v01/study-next.json) | 호출 수를 맞춘 1·2·3수 비교에서 첫 후보 수도 통제 |
| [LD52](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=695s) | 아직 모르는 과일 다섯 종류 전개 | 단위 실험 | 별도 분석 | [kinds](../../../../perception/planning/spatial/conditional_value.py) · [next](../../../../perception/planning/spatial/next_search.py) | 공개 뒤 조건부 선택과 고정 선택 비교 후 실제 세 수로 검증 |
| [LD53](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=706s) | 반대편 생존 경로 보존 | 단위 실험 | 계획 | — | 한쪽 쏠림 때만 반대편 후보를 남기고 순효과 측정 |
| [LD54](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=719s) | 탐색 끝에서 장기 가치 연결 | 단위 실험 | 계획 | — | 짧은 탐색 점수와 잎 상태의 잔여 가치를 중복 없이 합산 |
| [LD55](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=735s) | 탐색 결정을 교사로 재학습 | 단위 실험 | 계획 | — | 교사의 선택·위험·잔여량을 따로 저장하고 재학습 비교 |
| [LD56](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=741s) | 정책 단독과 탐색 결합 분리 | 평가·진단 | 계획 | — | 같은 정책과 시드에 검증·두 수·세 수·재학습을 각각 적용 |

## 첫 더블, 반복과 통합

| ID | 항목 | 역할 | 등록 시점 | 연결 자료 | 다음 검증 |
|---|---|---|---|---|---|
| [LD57](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=747s) | 두 수박을 만나게 해 공간 회복 | 단위 실험 | 관련 자료 | [mass](../../../../docs/research/v01/CASE_STUDY.md) · [routes](../../../../docs/research/v01/routes.json) · [selected](../../../../perception/configs/strategy/selected_case.json) | 선별 성공 사례와 독립적인 첫 수박 이후 도달률 평가 |
| [LD58](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=756s) | 첫 더블 이후 다시 더블 | 단위 실험 | 관련 자료 | [stage](../../../../perception/planning/spatial/stages.py) · [mass](../../../../docs/research/v01/CASE_STUDY.md) | 첫 제거 이후 생존 시간과 두 번째 제거를 별도 집계 |
| [LD59](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=765s) | 연속 성공과 기록의 희소성 | 평가·진단 | 관련 자료 | [stage](../../../../perception/planning/spatial/stages.py) · [mass](../../../../docs/research/v01/CASE_STUDY.md) | 전체 판을 분모로 제거 횟수 분포와 검열률 보고 |
| [LD60](https://www.youtube.com/watch?v=Z3_GzZGXbK8&t=670s) | 전체 구조를 한 정책에 연결 | 통합 | 계획 | — | 단위 비교 후 시범·점수 학습·관계망·위험·탐색·재학습을 순차 통합 |

## 조회와 검산

`perception` 폴더에서 `python -m planning.candidate_backlog LD18 LD19 LD21`로 항목을 조회한다. `python -m planning.candidate_backlog --check`로 ID, 구성, 출처, 코드 연결과 표를 검사한다. 별도의 전달 파일이 있으면 `--source 경로`를 더해 모든 원본 필드를 대조한다. 후보 파일을 수정한 뒤에는 `--render`로 이 표를 다시 만든다.
