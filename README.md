# Merge Simulator

독립적인 2D 원형 토큰 합성 퍼즐 환경이다. C++17 코어의 기본 환경은 Box2D를, [클래식 싱글플레이](docs/CLASSIC.md)는 PhysX를 사용한다. Python에서 단일·배치 환경, NumPy 관측, 스냅샷, JSONL 리플레이를 사용할 수 있다. 기본 물리와 규칙은 [configs/default.json](configs/default.json)에 있다.

클래식 웹 화면은 [로컬 리소스를 준비한 뒤](docs/CLASSIC.md) 저장소 루트에서 `docker compose -f compose.classic.yaml up -d --build`로 실행한다. [게임 열기](http://127.0.0.1:8781/) · [조작법과 전체 화면 픽셀 비교](docs/CLASSIC.md)

## Classic 실험

| 연구 | 구현과 실행 | 실측 결과 |
|---|---|---|
| 공간 배치와 원점수·생존의 관계 | [공간 지표와 보상](STRATEGY.md) | [전략 비교](STRATEGY_BENCHMARK.md) |
| 41칸에서 네 수를 내다본 선택을 학습 | [탐색과 신경망 학습](docs/research/v01/GRID41.md) | [비교 계획](perception/configs/experiments/grid41.json) |
| 사전학습 연장과 급격한 상승의 검증 | [장기 PPO 설계](LONG_HORIZON.md) | [학습량·비용과 단계 판정](LONG_HORIZON_BENCHMARK.md) |

[선별한 수박 쌍 제거와 실패 사례](docs/research/v01/CASE_STUDY.md) · [실험 콘솔 운영 방법](perception/docs/DASHBOARD.md)

[이동헌 영상 기반 학습 후보 LD01~LD60](perception/docs/experiments/next/LEE_BACKLOG.md) · [과일 간 관계를 반영한 A05S](perception/docs/experiments/next/EDGE_ATTENTION.md)

## 빌드

macOS Apple Silicon에서는 arm64 Python 3.11 이상, Xcode Command Line Tools, CMake 3.22 이상을 사용한다. Linux에서는 CMake 3.22 이상, C17/C++17을 지원하는 GCC 또는 Clang, Python 3.11 이상을 사용한다. Windows에서는 Visual Studio 2022 C++ Build Tools를 사용한다. 최초 CMake 구성에는 버전이 고정된 Box2D 3.2.0, nlohmann/json 3.11.3, PhysX 4.1.2 다운로드가 필요하다. 클래식 없이 빌드할 때는 `-DMERGE_SIM_PHYSX=OFF`를 지정해 PhysX를 생략할 수 있다.

macOS 및 Linux의 Release 빌드

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
./build/release/merge-sim configs/default.json 42 32 30 10
```

Windows PowerShell의 Release 빌드

```powershell
cmake -S . -B build/windows -G "Visual Studio 17 2022" -A x64
cmake --build build/windows --config Release --parallel
ctest --test-dir build/windows -C Release --output-on-failure
.\build\windows\Release\merge-sim.exe configs/default.json 42 32 30 10
```

Python 패키지와 도구

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[test,viewer,benchmark]"
python -m pytest -q
merge-sim-smoke --steps 10000
```

Windows에서는 가상 환경의 Python을 직접 호출할 수 있다.

```powershell
python -m venv .venv
$env:CMAKE_GENERATOR = "Visual Studio 17 2022"
.\.venv\Scripts\python.exe -m pip install ".[test,viewer,benchmark]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m merge_sim.smoke_test --steps 10000
```

## Python API

```python
from merge_sim import BatchSimulator, Simulator, Snapshot

env = Simulator(config_path="configs/default.json")
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(32)

checkpoint = env.snapshot()
serialized = checkpoint.to_bytes()
branch = env.clone()
branch.reseed_future(101)  # 현재·다음 토큰은 보존된다.
env.restore(Snapshot.from_bytes(serialized))

batch = BatchSimulator(num_envs=8, workers=4)
obs, info = batch.reset(seeds=list(range(8)))
obs, rewards, terminated, truncated, info = batch.step(actions=[32] * 8)
```

- 경로를 생략하면 설치 패키지에 포함된 기본 설정을 사용한다. `schema()`에서 차원을 조회한다. 기본 관측은 `objects` float32 [128, 15], `object_mask` bool [128], `global` float32 [13], `action_mask` bool [64], `danger_timer` 스칼라다. 배치에는 첫 차원 B가 추가된다. `global`은 현재 및 다음 토큰 원-핫, 보드 너비로 나눈 투하 위치, 투하 가능 여부, 남은 쿨다운 초 순서다. `danger_timer`는 제한 시간 대비 경과 비율이다.
- NumPy 단일 관측은 C++ 배열의 독립적인 메모리 소유권을 전달받는다. 배치 관측은 환경별 결과를 연속 배열로 묶는다. 이후 시뮬레이션이나 반환 배열의 수정이 다른 관측에 영향을 주지 않는다.
- `info["physics_ticks"]`는 이번 결정에서 실행한 틱 수다. `total_physics_ticks`는 에피소드 전체 틱 수다. `merges`는 C++에서 제공하며 Python은 `merge_events`와 `merge_count`를 반환한다. `debug_events` 설정은 추가 충돌점과 위치 보정 정보를 활성화한다. 오류가 발생하면 `info["error"]`와 `truncated`가 참이다. 종료 이유는 `danger_line`, `max_turns`, `invalid_physics_state`, `object_out_of_bounds`다.
- 배치 기본값은 `auto_reset=False`다. `reset_at(indices, seeds)`는 지정 순서대로 해당 환경의 관측과 info를 반환한다. 종료된 슬롯이 있으면 배치 `step()` 전에 초기화한다. `auto_reset=True`이면 완료된 슬롯은 그 단계의 보상과 종료 플래그를 반환하면서 관측을 새 에피소드로 교체한다. 원래 마지막 관측은 `info[i]["final_observation"]`에, 새 시드는 `info[i]["reset_seed"]`에 있다.
- 기본 최고 단계 규칙 `remove`는 두 토큰을 제거한다. `keep`은 최고 단계 접촉을 유지한다. 선택적 `score_table`은 모든 타입별 점수를 지정한다. 각 토큰은 `density`, `friction`, `restitution`을 재정의할 수 있다.
- 위험선은 토큰의 최상점으로 판정한다. 최초 물리 접촉 또는 `free_fall_timeout` 이후 위험 타이머에 반영한다. 상단은 열려 있으며 중심이 보드 경계에서 `out_of_bounds_margin` 이상 벗어나면 실행 오류로 종료한다. 합성 배치 보정과 깊은 겹침 복구의 설정은 [KNOWN_ISSUES.md](KNOWN_ISSUES.md)에 정리했다.

## 브라우저에서 실행

패키지를 설치한 환경에서 다음 명령을 실행하고 브라우저에서 `http://127.0.0.1:8765/`를 연다.

```sh
merge-sim-web --config configs/default.json --port 8765
```

Windows에서 가상 환경을 활성화하지 않은 경우 아래 명령을 사용한다.

```powershell
.\.venv\Scripts\python.exe -m merge_sim.web --config configs/default.json --port 8765
```

기본 플레이 화면은 576×800 뷰포트를 기준으로 구성된다. 보드를 클릭하거나 탭해 과일을 떨어뜨린다. 방향키로 위치를 고른 뒤 Space를 사용할 수도 있다. R 또는 게임 종료 후 재시작 버튼은 같은 시드로 새 게임을 연다.

시뮬레이션 도구를 열면 위치 슬라이더와 디버그 표시를 사용할 수 있다. P는 일시정지, 마침표는 물리 틱 1회, Enter는 결정 1회다. 시드를 입력해 초기화하거나 JSONL 리플레이를 열고 한 틱씩 확인할 수 있다. `JSONL 저장`은 완료된 결정까지 내려받는다. 웹에서 저장한 파일을 CLI로 검증하려면 `merge-sim-replay --debug-events verify 파일.jsonl`을 실행한다. 별도 설정으로 실행했다면 같은 `--config`를 추가한다.

웹 서버는 루프백 주소에 바인딩되며 브라우저 탭마다 C++ 시뮬레이터 세션을 생성한다. 시뮬레이션은 서버에서 실행하고 브라우저는 상태를 그린다.

11단계 환경에서는 과일 스프라이트로 보드, 투하 위치, 현재 및 다음 토큰, 합성 순서를 표시한다. 원본 PNG와 파일별 출처는 [웹 그래픽 리소스 폴더](python/merge_sim/web_assets/suikagame/)에 있다.

## 뷰어와 리플레이

```sh
merge-sim-viewer --config configs/default.json --seed 42
merge-sim-replay --config configs/default.json record build/run.jsonl --seed 42 --steps 100
merge-sim-replay --config configs/default.json verify build/run.jsonl
merge-sim-viewer --config configs/default.json --replay build/run.jsonl
```

뷰어에서 마우스나 방향키로 투하 위치를 선택한다. Space로 투하하고 P로 일시정지한다. 마침표는 물리 틱 하나, Enter는 결정 하나를 진행한다. R/S로 초기화와 시드 변경, C/V로 충돌과 속도 표시, L로 리플레이를 불러온다. 충돌점 표시는 디버그 이벤트를 수집한 실행에서 사용할 수 있다. pygame을 설치하면 `env.render_rgb(width=288, height=400)`으로 창 생성 없이 [400, 288, 3] uint8 프레임을 얻을 수 있다.

## 스냅샷과 재현성

기본 `exact`는 초기 시드, 투하·재시드 명령, 각 명령의 물리 틱을 재실행해 Box2D 접촉 캐시와 솔버 상태를 재구성한다. 복원 후 상태 해시가 일치해야 새 월드를 사용한다. 상태 해시는 정해진 바이트 순서의 IEEE 754 값, 내부 규칙 상태 및 명령 이력 지문을 포함한다. 동일 빌드와 설정을 기준으로 한다.

명시적으로 `snapshot("fast")` 또는 `clone("fast")`를 선택하면 Box2D 3.2.0의 실험적 네이티브 월드 이미지와 시뮬레이터 메타데이터를 메모리에 저장한다. `Snapshot.to_bytes()`는 두 모드 모두 재실행 가능한 저널을 직렬화한다. `Snapshot.from_bytes()`의 복원은 항상 `exact`다. 포맷 버전과 설정·빌드·엔진 호환성을 검사한다. 릴리스별 실측과 제한은 [KNOWN_ISSUES.md](KNOWN_ISSUES.md)에 기록한다.

## 벤치마크

```sh
merge-sim-benchmark --config configs/default.json --native-cli build/release/merge-sim \
  --steps 1024 --branches 32 --repeats 3 --output benchmarks/local.json
merge-sim-benchmark --scenario batch-4 --profile build/batch-4.prof
python -m pstats build/batch-4.prof
```

벤치마크는 워밍업 이후 독립 프로세스별로 처리량과 지연 시간을 기록한다. 배치 호출 지연은 8개 환경을 한 번에 진행하는 시간이다. 스냅샷 벤치마크의 결정 처리량에는 스냅샷 생성, 복원, 복제 비용이 포함된다. 초기 측정 환경과 측정값은 [benchmarks](benchmarks/)에서 확인한다.
