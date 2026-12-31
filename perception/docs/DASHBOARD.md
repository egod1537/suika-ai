# 연구 콘솔 · SSH 전용 운영

Mac을 소유한 사용자가 SSH로 로그인하고 브라우저에서 [로컬 콘솔](http://127.0.0.1:8782/)을 연다. 이 페이지는 Mac의 127.0.0.1에서만 수신한다. Cloudflare 인증서로 기존 Tunnel 목록을 조회했으며 호스트 경로, DNS, Caddy, Access, 다른 서비스의 설정은 변경하지 않았다. 운영자가 SSH 전용을 선택했다. 외부 HTTPS 연결은 사용하지 않는다.

## 연결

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
- 버전 롤백은 큐와 실행 중인 작업을 확인하고 체크포인트와 그 revision을 보존한 후, 이전에 검증한 Git revision과 lock으로 복귀하고 같은 공통 큐에서 웹을 재빌드한다. 사용자 데이터나 SQLite 파일을 지우지 않는다. 공개 라우팅 변경이 없으므로 다른 호스트의 프록시 설정을 되돌릴 필요가 없다.
- 내부 기록은 `$SUIKA_RUNTIME/logs/`, `$SUIKA_RUNTIME/jobs.sqlite3`, `$SUIKA_RUNTIME/runs/<job_id>/`에 둔다. 학습 체크포인트·원본 관측·로그 전체는 웹 다운로드 목록에서 제외한다. 보호 상태는 [런타임 한도](MAC_RUNTIME.md)와 같다.
