# 통합 실험 기준선

2026-12-31 19시 03분(한국 시간)에 별도 작업 트리에서 `feature/next-milestone-experiments`를 시작했다. [기준선과 파일 해시](baseline.json)는 `1246562`에 고정했다. `main`의 `b46af47`에서 97개 커밋이 추가되어 있었고 원래 Windows 작업 트리의 미커밋 변경은 보존했다. Mac의 실행 작업 트리는 깨끗했으며 원래 개인 작업 트리와 분리돼 있다. 기존 물리 모듈을 빌드한 `c37986e`부터 기준선까지 `src`, `include`, `bindings`의 변경은 없다.

## 검증 기록

Mac mini M4, 메모리 16GiB, macOS 26.3.1 arm64, Python 3.12.13, PyTorch 2.8.0에서 공통 실행기로 점검했다. 각 원본 로그는 Mac의 `$SUIKA_RUNTIME/runs/<ID>/console.log`에 보존한다.

| 작업 | ID | 결과 |
|---|---|---|
| 실행기 | `jd5594f7d99ef4a14` | 32개 통과 |
| 인식·학습·실행기 | `jc29cd13e8635450d` | 128개 통과, 실행기 중복 포함 |
| 대시보드 | `j4fa124ba8a424597` | 9개 통과, 경고 1개 |
| 시뮬레이터 | `j4f21800ba3db4dcd` | CTest 2개 및 Python 267개 통과. Mac에 개인용 배경 자료가 없어 1개 생략 |
| MPS | `j39d542c21c95440e` | 통과 |

기존 웹 화면의 100구간 시험은 두 판에 불과했다. F1 99.03%, 정밀도 98.69%, 재현율 99.37%, 작은 과일 재현율 99.79%, 중심 오차 0.551픽셀은 과거 관측치다. 조준선이 가려진 4판을 포함한 [20판 및 회귀 장면](../WEB_512.md)은 그 뒤의 학습과 분리한다. 새 표본이 없으면 독립 재검증을 주장하지 않는다.

## 구성과 연결 지점

| 범위 | 저장소 상대 경로 | 기존 계약 |
|---|---|---|
| 물리 및 리플레이 | `src/simulator.cpp`, `classic_board.cpp`, `batch.cpp`, `snapshot.cpp`, `bindings/module.cpp` | 50 Hz, 투하 뒤 다음 입력 가능 시점까지 진행하고 추가로 16틱을 보낸다. 기존 `step_timed`는 별도 Box2D 환경용이다. Classic은 스냅샷에서 명령을 다시 실행한다. |
| 화면 | `perception/perception/data/provider_web.py`, `adapters/web.py`, `contracts.py`, `inference/`, `training/` | 사용자 로컬 1920×1080 화면에서 2틱 간격 4장과 UI 영역을 읽는다. CNN 입력은 보드 128×192다. |
| 정책 | `perception/planning/{policy,rollout,learning,ppo,proposal,train_utils}.py` | `classic-public-512-v1`의 512개 투하만 사용한다. 객체당 4+11개 수치와 별도 마스크를 쓴다. |
| 탐색 | `perception/planning/{search,parallel,state,teacher_data}.py` | 기존 탐색은 64개 위치의 독립 환경에 맞춰졌다. 해당 점수는 Classic 비교표에 섞지 않는다. |
| 운영 | `perception/experiment_runtime/{profiles,scheduler,store,worker,supervisor}.py`, `perception/perception/training/resource_guard.py` | 고정된 요청과 스케줄러, 원장, 작업별 감시, 중단·재개를 공유한다. |
| 현황판 | `perception/research_dashboard/{api,read,public}.py`, `perception/web/src` | 상세 지표와 제어는 인증된 비공개 API, 외부 현황판은 제한된 읽기 전용 통계만 사용한다. |

기존 투하 좌표는 두 끝을 포함해 0.444에서 5.604까지다. 기존 2,000투하 제한은 재현용 설정에 보존한다. 새 실험에는 같은 물리와 좌표를 유지하고 투하 한도만 200,000으로 확장한다. 별도 결정·틱·실행 시간 한도를 먼저 만날 수 있다.

## 기준 정책

[기존 PPO 학습 기록](../PPO_512.md)과 실행별 actor 체크섬을 보존했다. 같은 예산의 기존 구조를 먼저 재현한다. 새 후보에 대한 정책 선정을 위해 시험 시드를 열지 않는다. 수박 한 개를 만들면 최고 단계 생성으로 세고, 같은 최고 단계 두 개가 합쳐져 사라진 이벤트만 사이클 성공으로 센다.
