# 클래식 1인 플레이

빌드 27277319의 한국어 클래식 인게임을 대상으로 한다. 저장소 루트에서 실행한다.

시뮬레이션과 학습에는 게임 리소스가 필요 없다. 웹 화면과 리소스 검증에 쓰는 원본 텍스처, 글꼴, 오디오, `sprites.json`은 공개 저장소에서 제외한다. 처음 설치할 때는 사용 권한이 있는 로컬 입력을 `analysis/recovered-27277319`에 준비하고 Docker 빌드 또는 Python 패키지 설치 전에 `python tools/export_classic.py`를 실행한다. 기본 출력 경로는 `python/merge_sim/web_assets/classic/`이다.

```powershell
docker compose -f compose.classic.yaml up -d --build
docker compose -f compose.classic.yaml ps
```

[게임 열기](http://127.0.0.1:8781/) · [같은 순서로 다시 플레이](http://127.0.0.1:8781/?seed=42) · [시작 연출 건너뛰기](http://127.0.0.1:8781/?skip_intro) · [Windows 색상 설정](http://127.0.0.1:8781/?profile=windows)

기본 포트는 **127.0.0.1의 8781**이다. 다른 포트를 원하면 실행 전에 PowerShell에서 `$env:CLASSIC_PORT = "8782"`처럼 설정한다. 중지할 때는 `docker compose -f compose.classic.yaml down`을 사용한다. 실행 중인 판은 서버 메모리에 있고 완료된 점수와 음소거 설정은 브라우저에 남는다.

브라우저의 기본 투하 구간은 `configs/steam-classic-512.json`에 정의한 512개다. 1920×1080 해상도에서 양 끝을 포함해 약 1.09px 간격이다. 마우스 좌표는 이전과 같이 연속값을 보존한다. 64개 위치로 저장한 이전 리플레이는 `merge-sim-classic --config configs/steam-classic.json`으로 연다.

## 조작

| 동작 | 입력 |
| --- | --- |
| 과일 이동 | 마우스 이동, 터치 드래그, ← →, A D |
| 떨어뜨리기 | 보드 클릭, 드래그 후 손 떼기, Z, Space, Enter |
| 정지와 재개 | Esc, V, P 또는 오른쪽 아래 메뉴 |
| 메뉴 선택 | 방향키로 이동한 뒤 Enter 또는 버튼 클릭 |
| 새 판 | R로 즉시 시작하거나, 정지 메뉴에서 재도전을 선택하고 확인 |
| 로컬 순위 | Q와 E로 오늘의·월간·종합 득점 순위 전환, C로 갱신 |
| 소리 켜고 끄기 | M |

시작 연출은 클릭이나 키 입력으로 넘길 수 있다. 브라우저에 따라 배경음은 첫 입력 뒤에 시작한다. 일반 플레이에서는 탭을 열거나 새 판을 시작하면 새로운 시드를 사용한다. `?seed=42`처럼 주소에 지정하면 재도전에도 해당 시드를 쓴다. 시드가 같아도 투하 좌표와 입력 시점이 달라지면 충돌 결과가 바뀐다.

## 엔진과 화면

- [시뮬레이터](../src/simulator.cpp)가 입력을 확인하고 투하와 프레임 진행을 조율한다. [런타임](../src/runtime.hpp)은 매 게임에 에피소드, 입력 기록, 물리 보드 하나를 연결한다. 클래식은 [PhysX 4.1.2](../src/classic.cpp)를 쓰며 [설정](../configs/steam-classic.json)에 과일별 충돌 반경과 점수표가 있다.
- [Python 서버](../python/merge_sim/web.py)가 탭마다 [세션](../python/merge_sim/web_session.py)을 하나씩 관리한다. [브라우저 명령 큐](../python/merge_sim/web_assets/classic-transport.js)는 한 번에 한 요청을 전송한다. 32개 세션이 차면 가장 오래 사용하지 않은 세션이 만료된다.
- [웹 렌더러](../python/merge_sim/web_assets/classic-render.js)가 16:9 보드와 한국어 UI를 그린다. WebGL 2를 쓸 수 있으면 [플레이 영역과 시작 연출](../python/merge_sim/web_assets/classic-webgl.js)을 GPU에서 처리하고, 소프트웨어 환경에서는 Canvas 2D로 처리한다. 게임을 실행할 때 Unity, Steam, 네이티브 그래픽 프로그램을 설치할 필요가 없다.
- 물리는 원본의 50Hz 고정 간격을 따른다. [브라우저 보간](../python/merge_sim/web_assets/classic-motion.js)은 약 30ms의 포즈 이력을 두고 화면 갱신마다 과일 ID별 위치와 회전을 계산한다. 새 과일은 원래 과일의 마지막 위치에서 임의로 이동시키지 않는다. 보간된 값은 충돌이나 점수 계산에 쓰지 않는다.
- 스토리, 서커스, 멀티플레이, Steam 온라인 순위는 범위에서 제외했다. 타이틀은 1인 플레이로 돌아가기 위한 간소화 화면이고 순위는 해당 브라우저에 저장된 기록이다.

### 투하 한 번을 추적하는 순서

1. `Simulator::StartDrop`이 투하 위치를 검증하고 입력을 기록한다. [에피소드](../src/episode.cpp)는 턴별 이벤트를 비우고 새 과일의 ID와 시작 상태를 정한다.
2. [클래식 보드](../src/classic_board.cpp)의 `AdvanceFrame`이 프레임에 속한 물리 틱을 모두 실행한다. 착지하거나 먼저 합체된 과일은 한 번만 다음 과일을 꺼낸다. 마지막 틱의 부모 위치로 합체를 처리한 뒤 종료와 다음 입력 가능 여부를 판정한다. 학습용 결정은 착지 시 끝나고 실시간 플레이에서는 조준 중에도 물리가 진행된다.
3. [Box2D 보드](../src/box_board.cpp)는 투하 시 다음 과일을 꺼낸다. 방출 대기, 합체 예약, 겹침 보정과 안정 판정을 틱 단위로 처리한다. 두 보드 모두 합체 결과를 `Episode::AddMerge`에 전달해 점수와 이벤트를 함께 갱신한다.
4. [상태 조회](../src/observation.cpp)는 같은 에피소드에서 학습용 관측값과 화면용 상태를 각각 읽는다. 웹의 `frame_state()`는 화면과 턴 통계를 반환한다. 합체 뒤 잠시 남는 과일 잔상은 학습용 물체 목록에 들어가지 않는다.

[스냅샷](../src/snapshot.cpp)은 복원한 게임의 상태 해시를 확인한 뒤 실행 중인 게임을 교체한다. 클래식은 입력과 프레임 경계를 재생하고, Box2D의 빠른 복원은 저장한 물리 상태를 사용한다. [JSONL 재생](../python/merge_sim/replay.py)은 기록된 턴의 틱 수를 따른다. 빌드 식별자가 바뀌면 이전 빌드의 스냅샷과 JSONL을 직접 불러올 수 없다. 리팩터링 전후 비교에는 동일한 장면 입력으로 양쪽에서 새로 만든 보고서를 사용한다.

### 브라우저의 그래픽 설정

이 PC에서 Chromium은 ANGLE을 통해 WebGL 2 명령을 Direct3D 11로 처리한다. 그래서 GPU 진단 화면에 D3D11이라고 표시된다. 게임의 C++ 엔진에는 렌더링 장치가 없고 브라우저가 직접 캔버스를 그린다.

| 주소 옵션 | 용도 |
| --- | --- |
| 기본값인 `?profile=mesa` | 격리 게스트의 Mesa 색 변환을 재현한다. WebGL 2를 쓸 수 없으면 Canvas 2D로 전환한다. |
| [`?profile=windows`](http://127.0.0.1:8781/?profile=windows) | [GPU 렌더러](../python/merge_sim/web_assets/classic-device.js)로 Windows 원본의 압축 텍스처와 화면 전체를 처리한다. 부동소수점 색상 버퍼와 sRGB S3TC가 필요하다. GPU와 드라이버에 따라 색상 반올림이 달라질 수 있다. |
| [`?raster=canvas`](http://127.0.0.1:8781/?raster=canvas) | 게임에서 WebGL을 쓰지 않고 Canvas 2D 경로를 확인한다. 브라우저 자체의 창 합성에는 GPU가 사용될 수 있다. |

개발자 도구에서 `document.body.dataset.raster`와 `document.body.dataset.profile`을 읽으면 현재 렌더링 방식과 색상 설정을 확인할 수 있다.

## 로컬 빌드와 리소스

Windows에서 Python 3.11 이상, CMake 3.22 이상, Visual Studio 2022 C++ 빌드 도구를 사용한다. 첫 빌드에서는 CMake가 버전과 해시를 고정한 Box2D, nlohmann/json 및 PhysX 소스를 내려받는다. 기본 빌드의 `MERGE_SIM_PHYSX=ON`을 유지한다. PhysX 라이선스는 패키지의 `merge_sim/licenses/PhysX.md`에 포함된다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[test,parity]"
.\.venv\Scripts\merge-sim-classic.exe --port 8781
```

Docker와 직접 실행한 서버는 동시에 같은 포트를 쓸 수 없다. 패키지의 `merge-sim-web --config configs/steam-classic.json --port 8781`도 같은 화면을 띄운다.

[추출기](../tools/export_classic.py)가 로컬 입력을 읽고 텍스처와 글꼴, 소리, 시작 연출의 삼각형과 애니메이션 곡선을 내보낸다. 생성된 `sprites.json`에 출처와 SHA-256이 있다. 원본 리소스의 권리는 각 권리자에게 있다. 복구 폴더, Steam 가상 머신, 비교용 캡처는 웹 서버의 빌드 컨텍스트에서 제외된다. 아래 명령은 기존 출력과 대조할 때 별도 폴더를 사용한다.

```powershell
.\.venv\Scripts\python.exe tools/export_classic.py --output build/classic-check/re-export
```

색 변환 표 `llvmpipe.json`은 [색상 측정 코드](../tools/isolated-vm/color_probe.py)로 계측한 독립적인 색상 램프다. 기준 장치의 질감 필터링과 밝기 변환에서 생기는 반올림을 재현하는 데 쓴다. 비교용 화면을 게임에 넣지 않는다.

## 재현 검증

기준은 같은 해상도에서 **전체 픽셀의 RGB가 모두 정확히 같은 비율이 장면마다 99% 이상**인 것이다. 한 채널이 1만큼 달라도 불일치로 계산한다. 화면을 자르거나 크기를 조정하지 않는다. 보드 안쪽 비율과 채널별 허용 오차가 있는 수치는 진단용이다.

원본은 격리된 Steam 게스트에서 실행했다. 보존된 원본 PNG는 `build/classic-check/original/`에 있다. [입력 기록](../tools/isolated-vm/classic-scenes.json)에 과일 순서, 마우스 좌표, 투하 뒤의 틱 수, 업데이트 경계, 점수와 UI 시간을 기록했다. 원본의 정확한 시드와 모든 호출 시각을 알 수 없어 관측한 과일 순서를 지정하고 낙하 거리와 UI 움직임에서 시각을 추정했다. 시작 연출은 방울과 커튼이 원본 애니메이션 곡선을 따라 움직인 거리로 재생 시점을 추정했다. 정지해 있는 긴 대기 시간은 줄였다.

[검증기](../tools/isolated-vm/verify_classic.py)는 입력을 브라우저에서 재생하고 C++ 계산 결과를 그린 뒤 전체 탭을 캡처한다. 검증 모드에서 물리 틱과 장식 애니메이션 시계를 따로 맞춘다. 과일의 위치나 회전을 주입하는 API는 없다. 내용이 완전히 같은 원본은 바이트 단위로 확인한 후 한 번만 센다. 각 회차를 JSONL로 저장하고 새 C++ 세션에 다시 입력해 매 투하의 상태 해시와 최종 점수, 틱, 물체 목록이 같은지도 확인한다.

### 측정한 장면

격리 게스트에서 캡처한 212장 중 타이틀 메뉴 6장과 중복 11장을 제외했다. 1080p에서 7번, 720p에서 5번 투하한 두 기록을 사용했다. 비교한 195장에는 시작 연출, 조준, 낙하, 착지, 합체, 연쇄 합체, 일시 정지와 재개가 들어 있다.

| 원본 | 웹 렌더링 | 크기 | 통과 | 최저 일치율 | 장면별 평균 |
| --- | --- | --- | ---: | ---: | ---: |
| 격리 게스트 | WebGL 2 | 1920×1080 | 119/119 | 99.2165% | 99.5733% |
| 격리 게스트 | WebGL 2 | 1280×720 | 76/76 | 99.3658% | 99.5857% |
| 격리 게스트 | Canvas 2D | 1920×1080 | 119/119 | 99.2167% | 99.5737% |
| 격리 게스트 | Canvas 2D | 1280×720 | 76/76 | 99.3657% | 99.5861% |
| Windows 빈 보드 | WebGL 2 | 1920×1080 | 1/1 | 99.2632% | 99.2632% |
| Windows 빈 보드 | WebGL 2 | 1280×720 | 1/1 | 99.0538% | 99.0538% |

WebGL 2는 Windows의 헤드리스 Chromium 153에서 측정했다. 위 표의 99% 기준은 해당 입력과 시간에 맞춘 **전체 화면**에 적용한다. 예를 들어 `seven/015`에서는 2,073,600픽셀 중 2,057,353픽셀이 같았다. 이 장면에서 보드 부분만 따로 계산한 일치율은 약 98.84%다. 충돌 후 구르는 과일의 회전, 글자 경계와 색상 반올림에서 차이가 남아 있다. 임의의 플레이나 결과 화면까지 같은 수치를 보장하지 않는다. 게임 종료와 점수 저장, 재시작은 실시간 플레이로 별도 검사한다.

현재 로컬 보고서는 [시작](http://127.0.0.1:8783/#calib6), [낙하](http://127.0.0.1:8783/#one-003), [연쇄 합체](http://127.0.0.1:8783/#seven-008), [최저 일치율 장면](http://127.0.0.1:8783/#seven-015), [Canvas 2D](http://127.0.0.1:8783/canvas/#seven-008), [Windows 빈 보드](http://127.0.0.1:8783/windows/#steam-game-ready)에서 확인할 수 있다. 포트 8783은 비교용 정적 서버로 게임 서버와 별개다.

현재 비교 컨테이너는 `docker stop suika-classic-compare`로 중지하고 `docker start suika-classic-compare`로 다시 열 수 있다. 컨테이너가 없으면 다음 명령으로 만든다. `$report`에는 보고서의 `index.html`이 들어 있는 폴더를 지정한다.

```powershell
$report = (Resolve-Path ./build/classic-check/docker-webgl).Path
docker run -d --name suika-classic-compare --read-only --cap-drop ALL `
    --security-opt no-new-privileges --publish 127.0.0.1:8783:8000 `
    --mount "type=bind,source=$report,target=/report,readonly" `
    --workdir /report suika-classic:local python -B -m http.server --bind 0.0.0.0 8000
```

### Docker에서 Canvas 2D 비교

게임 컨테이너가 실행된 상태에서 PowerShell 7로 실행한다. 비교 전용 컨테이너에서 Chromium을 열고 원본 캡처 폴더를 읽기 전용으로 연결한다. 실행할 때마다 새 보고서 경로가 출력된다. 위 Canvas 2D 측정에는 컨테이너의 Chromium 156을 사용했다.

```powershell
.\tools\isolated-vm\verify_classic.ps1
```

### WebGL 2 비교와 실시간 플레이

아래 명령은 로컬 헤드리스 Chromium과 8781 포트의 서버를 쓴다. 캡처 파일과 비교 결과가 덮어써지지 않도록 새로운 출력 폴더를 지정한다.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m playwright install chromium
$run = [guid]::NewGuid().ToString("N")
& $python tools/isolated-vm/verify_classic.py build/classic-check/original "build/classic-check/webgl-$run" --port 8781 --raster webgl
& $python tools/isolated-vm/play_classic.py --port 8781 --raster webgl --controls --width 1920 --turns 200 --output "build/classic-check/play-$run"
```

별도로 보관한 Windows 원본 두 장은 첫 투하 전의 빈 보드다. 이 비교에는 [Windows 전용 입력 기록](../tools/isolated-vm/classic-windows.json)을 사용한다. `build/steam-game-ready-1920.png`와 `build/steam-game-ready.png`가 필요하다.

```powershell
& $python tools/isolated-vm/verify_classic.py build "build/classic-check/windows-$run" --port 8781 --raster webgl --profile windows --scenes tools/isolated-vm/classic-windows.json
```

화면 보고서의 `index.html`에서 슬라이더로 원본과 웹을 비교하거나 다른 픽셀만 주황색으로 볼 수 있다. 화면에 포인터를 올리면 해당 좌표와 양쪽의 RGB 값이 나온다. `metrics.json`에는 장면별 일치율, 점수, 활성 과일과 양쪽 파일의 해시가 있다.

### 수정 전후 픽셀 회귀 검사

[픽셀 회귀 검사](CLASSIC-BENCHMARK.md)에서 기준 빌드 비교, 한국어 보고서와 Python API를 설명한다.

실시간 검사는 일반 게임 시계로 플레이하며 렌더 함수의 호출 간격과 낙하 과일의 Y좌표 변화를 센다. `same_y_frames`에는 클릭 직후 보간을 위해 대기한 프레임이 포함된다. `moving_fps`와 `moving_same_y_frames`는 첫 움직임 이후부터 착지 전까지 집계한다. `crowded`는 과일 스프라이트가 20개 이상인 구간이다. 브라우저에 전달된 포즈 기준의 측정이며 모니터 신호를 계측하지 않는다. `--controls`를 지정하면 터치, 음소거, 메뉴, 화면 크기 변경, WebGL 컨텍스트를 잃었을 때의 Canvas 전환도 확인한다.

이 PC의 기본 설정으로 진행한 1080p WebGL 2 실시간 검사에서는 107회 투하 후 857점으로 종료했다. 움직이기 시작한 후 낙하 구간의 평균은 59.48fps였다. 3,842개 간격에서 같은 Y좌표가 연속으로 나타난 경우는 없었다. 스프라이트 20개 이상인 1,500개 간격의 평균은 58.89fps였다. 클릭 직후의 대기까지 포함하면 전체 4,058개 간격 중 109개에서 높이가 같았다. 이 값은 장치 부하와 입력 시점에 따라 달라진다.

### 회귀 테스트

```powershell
cmake -S . -B build/classic-tests -G "Visual Studio 17 2022" -A x64
cmake --build build/classic-tests --config Release --parallel 2
ctest --test-dir build/classic-tests -C Release --output-on-failure
.\.venv\Scripts\python.exe -m pytest tests/python -p no:cacheprovider -q
node --test tests/web/classic.test.mjs
.\.venv\Scripts\python.exe -B -m unittest discover -s tools/isolated-vm -p test_measure.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tools/isolated-vm -p test_classic_benchmark.py
```

웹 단위 테스트는 Node.js 22.7 이상을 사용한다. 60·90·120·144·165·240Hz의 가상 프레임 간격을 입력해 보간과 합체 경계를 검사한다. 이 검사는 해당 주사율의 실제 기기 성능을 보증하지 않는다.
