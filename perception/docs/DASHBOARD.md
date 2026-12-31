# 웹 현황판과 운영 콘솔

[Suika AI 현황판](https://suika.mangagaki.net)은 로그인 없이 열린다. 점수, 과일 검출 F1, 투하 횟수와 학습 곡선을 3초마다 갱신한다. 백그라운드 탭의 주기는 15초다. 웹 화면을 이용한 플레이와 게임 상태를 직접 받은 평가는 따로 표시한다. 완주하지 못했거나 잘못된 행동이 나온 평가 묶음은 대표 점수에서 제외한다. 최초 1판과 이후 여러 판의 표본 크기를 함께 표시한다.

## 공개 경로

- `research_dashboard/public.py`가 미리 읽은 HTML, CSS, JS와 메모리의 숫자 요약만 응답한다. 3초마다 별도의 읽기 전용 SQLite 연결로 고정 쿼리를 수행한다. 각 브라우저 요청은 파일 경로나 SQL을 지정할 수 없다. 원본 RGB, 동영상, 훈련 자료, 실행 ID, 경로, 로그, 조작 기능은 이 프로세스의 응답에 없다.
- `GET`과 `HEAD`만 지원하며 주소는 `/`, `/style.css`, `/app.js`, `/live.json`이다. Host가 다르면 421, 등록되지 않은 주소와 쿼리는 404, 쓰기 요청은 405다. 내용이 준비되지 않으면 JSON 요청은 503으로 응답한다. 운영 콘솔의 HTTP API와 WebSocket은 라우팅하지 않는다.
- Mac 사용자 서비스 `local.merge.research.public`은 `127.0.0.1:8783`에서만 수신한다. `local.merge.research.tunnel`은 전용 Cloudflare Tunnel로 이 호스트만 연결한다. 나머지 호스트는 HTTP 404로 끝난다. 사용자가 지정한 이 주소에만 기존 레코드 덮어쓰기 없이 CNAME을 추가했다. 기존 터널, Caddy, 다른 서비스, 영역 TLS 수준은 유지했다.
- 연결 정보와 로그는 `$SUIKA_RUNTIME/public-ingress/`에 보관한다. 디렉터리 권한은 0700, 설정과 연결 파일은 0600이다. 인증서와 토큰은 Git, 대시보드, 측정 보고서에 넣지 않는다. 구성 방식은 [Cloudflare Tunnel 설정 문서](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/local-management/configuration-file/)와 [공개 경로 안내](https://developers.cloudflare.com/tunnel/concepts/routing/)를 따른다.

[런타임 환경](MAC_RUNTIME.md)을 설정한 뒤 기존 전용 설정을 재사용한다. 아래 명령은 이미 구성된 Mac에서 현황판을 재시작하고 경로를 검사한다. 일반 운영에서는 DNS를 추가로 만들 필요가 없다.

```sh
.venv/bin/python scripts/mac_services.py public restart
cloudflared tunnel --config "$SUIKA_RUNTIME/public-ingress/config.yml" ingress validate
curl -fsS -H 'Host: suika.mangagaki.net' http://127.0.0.1:8783/live.json -o /dev/null
.venv/bin/python scripts/mac_services.py tunnel start
curl -fsS https://suika.mangagaki.net/live.json -o /dev/null
```

독립 배포 시에는 검증한 커밋의 `research_dashboard/public.py`, `research_dashboard/public_site`, `scripts/mac_services.py`만 `$SUIKA_RUNTIME/public-src/<commit>/`에 풀고 해당 디렉터리의 서비스 스크립트를 실행한다. 학습 중인 체크아웃은 그대로 유지한다. 이전 판으로 되돌릴 때도 이전 커밋의 서비스 스크립트로 `public restart`를 실행한다.

외부 연결만 중단할 때는 `.venv/bin/python scripts/mac_services.py tunnel stop`으로 전용 커넥터를 내린다. 영구 철회할 때는 소유자가 해당 도메인의 신규 CNAME이 이 전용 터널을 가리키는지 확인한 뒤 해당 레코드만 제거한다. 도메인의 다른 레코드와 인증서를 보존한다. `public stop`으로 현황판만 중단해도 실행기와 안전 감시는 계속 동작한다.

### 배포 검증

2026-12-31 두 기기에서 HTTPS 200과 인증서 검증 성공을 확인했다. Chrome에서 TLS 1.3, 쿠키 없는 접속, 실시간 갱신과 320·390·768·1440px 화면을 확인했다. 공개 주소의 운영 경로는 404, 쓰기 요청은 405였다. 기존 활성 터널 수는 변경 전후 9개였다.

## SSH 운영 콘솔 연결

Mac의 SSH 호스트 키를 먼저 신뢰할 수 있는 경로로 확인하고 평소 쓰는 SSH 목적지를 이용한다. 다른 기기에서 접근할 수 있는 인터페이스에는 포워딩하지 않는다.

Windows PowerShell의 `perception` 폴더에서 다음 명령을 입력한다. `$Destination`은 Mac의 기존 SSH 별칭 또는 계정과 호스트명이다.

```powershell
.\scripts\dashboard_ssh.ps1 -Destination $Destination
```

SSH 터미널에 표시되는 2분짜리 코드로 브라우저에 로그인한다. 일회용 코드와 세션 쿠키는 로그나 메신저에 공유하지 않는다. 창을 열어 둔 채 사용하고 끝나면 콘솔에서 로그아웃한 뒤 터미널에서 Enter를 누른다. 터널을 유지한 상태에서 코드가 다시 필요하면 두 번째 터미널에서 같은 스크립트에 `-TicketOnly`를 추가한다. 서비스 재시작 시 기존 세션은 무효화된다. 로그인 세션의 최대 수명은 8시간이다.

표준 SSH로 연결할 때는 첫 번째 터미널에 포트 포워딩을 유지한다.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8782:127.0.0.1:8782 "$DESTINATION"
```

두 번째 터미널에서 동일한 Mac 계정으로 접속한 뒤 아래 명령을 실행한다.

```sh
cd ~/proj/suika-ai-p1/perception
export SUIKA_RUNTIME="$HOME/proj/suika-ai/runtime"
.venv/bin/python -m research_dashboard ticket
```

브라우저 주소에는 정확히 `http://127.0.0.1:8782/`를 사용한다. 서버가 Host와 Origin을 확인한다. 공개 상태 확인은 `/healthz`로 제한한다. 로그인 후 `/api/v1/health`에서 인증과 제어 상태를, `/api/v1/openapi.json`에서 API 계약을 확인할 수 있다. 임의 명령이나 로컬 경로를 전송할 수 없다. 제어 요청에는 현재 세션에 연결된 CSRF 검사가 적용된다.

## Mac 서비스

[런타임 환경](MAC_RUNTIME.md)을 설정하고 제어기를 시작한 상태에서 다음 순서로 실행한다. 빌드 상태가 succeeded가 되면 대시보드를 시작한다.

```sh
sh scripts/mac_runtime.sh submit ui-production
sh scripts/mac_runtime.sh list
.venv/bin/python scripts/mac_services.py dashboard start
```

- `~/Library/LaunchAgents/local.merge.research.dashboard.plist`와 `local.merge.research.controller.plist`는 서로 독립적인 사용자 LaunchAgent다. SSH나 브라우저를 닫아도 Mac에서 실행이 계속된다. 로그인 전 부팅 환경은 검증하지 않았다.
- 브라우저의 실행 목록에서 작업을 선택하고 진행 구간, 자원, 학습 곡선, 제한된 로그, 공유된 산출물을 확인한다. 중단과 재개는 해당 실행의 상태 및 허용된 작업 종류에 따라 제공된다.
- 대시보드만 내리려면 `.venv/bin/python scripts/mac_services.py dashboard stop`을 사용한다. `restart`로 다시 등록할 수 있다. 실행 중인 학습과 watchdog은 계속 작동한다.
- 버전 롤백은 큐와 실행 중인 작업을 확인하고 체크포인트와 그 revision을 보존한 후, 이전에 검증한 Git revision과 lock으로 복귀하고 같은 공통 큐에서 웹을 재빌드한다. 사용자 데이터나 SQLite 파일을 지우지 않는다. 현황판의 독립 배포는 위의 공개 경로 절차로 되돌린다.
- 내부 기록은 `$SUIKA_RUNTIME/logs/`, `$SUIKA_RUNTIME/jobs.sqlite3`, `$SUIKA_RUNTIME/runs/<job_id>/`에 둔다. 학습 체크포인트·원본 관측·로그 전체는 웹 다운로드 목록에서 제외한다. 보호 상태는 [런타임 한도](MAC_RUNTIME.md)와 같다.

### 공개 수치 읽기

PPO 실행 중에는 맨 위에서 최근 최대 30개 구간의 정상 종료 판 평균, 같은 실행의 누적 투하와 완주 수, 물리 오류 수를 볼 수 있다. 진행 중인 구간을 반영하는 진행률과 마지막으로 저장된 구간의 누적 투하에는 시간 차이가 있다. 100만 회 이상 실행을 끝낸 최근 여섯 작업은 별도 표에 표시한다. 모델별 학습 방법과 각 지표의 의미는 [512개 위치 선택 신경망 학습](experiments/PPO_512.md)에 기록했다.

웹 화면의 대표 점수는 오류 및 불법 행동 없이 전 판을 완주한 평가에서 가져온다. 중단한 검증의 일부 완주 기록은 진행 상태에 따로 표시한다. 과거 평가 표에서는 완주한 판만 평균에 포함하고 중단 수를 함께 표시한다. 같은 정책의 화면 입력과 상태 입력은 동일한 시드의 유효한 쌍이 모두 있을 때 비교한다. 막대의 다른 정책 평가는 판수가 다를 수 있다.

최근 전체 재생은 0점의 빈 보드에서 결과창까지 검증한 기록이다. 점수, 투하 횟수, 재생 시간만 공개한다. 이후 평가에서 512개 위치 사용 분포가 기록되면 인접한 32개 위치를 한 구간으로 묶어 총 16개 막대로 표시한다. 각 구간의 투하 수와 비율은 클릭하거나 방향을 옮겨서 볼 수 있다. 개별 명령 순서와 시드를 공개하지 않는다.
