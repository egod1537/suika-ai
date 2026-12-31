# 클래식 픽셀 회귀 검사

저장소 루트에서 실행한다. 비교할 클래식 웹 서버를 먼저 띄우고 승인한 빌드의 보고서 폴더를 고정 기준으로 사용한다. 현재 로컬의 Docker Canvas 2D 기준은 `build/classic-check/docker-webgl/canvas`다. 새 빌드를 켠 뒤 다음 명령을 실행하면 같은 195장을 재생한다.

```powershell
.\tools\isolated-vm\verify_classic.ps1 -Baseline build/classic-check/docker-webgl/canvas
```

보고서에서는 Steam 원본, 기준 웹, 현재 웹을 함께 볼 수 있다. 원본과의 일치율 변화는 `%p`로 표시하고, 기준 웹에서 바뀐 픽셀은 원본 일치율이 같아도 집계한다. 표는 실패와 원본 일치율 하락이 큰 장면을 먼저 보여 준다. 각 플레이 기록에서 처음 달라진 장면과 투하 번호가 표시된다. 웹 빌드 간 합체 이벤트와 점수 차이는 화면을 캡처하지 않은 투하에서도 리플레이로 확인한다. 기존 장면별 99% 기준과 기록에 명시된 상태를 검사한다. 기준 웹 변경량을 차단하려면 `-MaxWebChangePP 0`, 원본 일치율 하락에 별도 한도를 두려면 `-MaxOriginalLossPP 0.05`처럼 지정한다.

로컬 Python에서도 같은 API를 호출할 수 있다. `pip install ".[parity]"`로 설치한 뒤 `from classic_benchmark import capture_suite, compare_reports`를 사용한다. `capture_suite(scenes, output, references=references, port=8781, raster="canvas")`는 PNG, `scenes.json`, `metrics.json`, 물리 리플레이를 저장한다. `compare_reports(baseline, candidate, output, max_original_loss_pp=0.05)`는 `comparison.json`과 바로 열 수 있는 `index.html`을 저장한다. 두 함수는 결과 딕셔너리를 반환하며 `ok`, `errors`, `results` 키로 판정, 실행 오류, 장면별 결과를 확인할 수 있다. 출력 폴더는 실행마다 새 경로를 사용한다.

브라우저를 다시 띄우지 않고 두 보고서를 비교할 수도 있다. 동일한 입력 기록과 원본 PNG, 브라우저 버전, 색상 프로파일과 렌더러를 사용해야 한다.

```powershell
merge-sim-classic-benchmark compare $baseline $candidate $comparison --max-original-loss-pp 0.05
```

[추가 플레이 기록](../tools/isolated-vm/classic-stress.json)은 벽 쪽 투하, 중앙 쌓기, 한 판의 게임 종료를 36개 체크포인트로 검사한다. 이 기록은 웹 빌드 간 비교에 사용하며 Steam 원본 일치율은 기존 캡처가 있는 기록에서 측정한다.

새 사례를 추가할 때는 장면 파일의 `runs`에 고유한 `id`를 지정한다. 해상도, 투하 좌표, 캡처까지 진행할 물리 틱과 HUD 시간을 기록하고, 원본과 비교할 때는 장면 이름과 같은 경로의 PNG를 원본 폴더에 둔다. 장면을 추가한 뒤에는 새 장면 목록으로 승인 빌드도 한 번 캡처해 두 결과의 입력 조건을 맞춘다.

```powershell
merge-sim-classic-benchmark capture tools/isolated-vm/classic-stress.json build/classic-check/stress-baseline
# 새 빌드를 띄운 뒤 실행
merge-sim-classic-benchmark capture tools/isolated-vm/classic-stress.json build/classic-check/stress-candidate `
    --baseline build/classic-check/stress-baseline --max-web-change-pp 0
```

CLI 종료 코드는 `0` 통과, `1` 기준 위반, `2` 입력 또는 재생 오류다. 도중에 재생이 끊기면 이전에 캡처한 장면과 오류가 보고서에 남는다.
