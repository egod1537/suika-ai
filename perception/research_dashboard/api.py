import asyncio
import re
import sqlite3
import time
from collections import deque
from typing import Literal
from urllib.parse import parse_qs

import psutil
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import ValidationError

from experiment_runtime.contracts import (
    ID,
    Contract,
    Event,
    Selection,
    State,
    Status,
    utc,
)
from experiment_runtime.paths import BLOCK, PROJECT, ROOT, confined, run_dir
from experiment_runtime.profiles import input_kinds, recipes
from experiment_runtime.service import call
from experiment_runtime.store import Blocked, Conflict
from experiment_runtime.telemetry import tail

from . import strategy
from .auth import COOKIE, LIFETIME, Auth
from .experiments import experiments
from .read import (
    history,
    job_summary,
    last_event,
    overview,
    reader,
    roots,
    verified_file,
)

LOGIN = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Suika · 연구 콘솔</title><style>
*{box-sizing:border-box}body{display:grid;place-items:center;margin:0;min-height:100dvh;background:#10151b;color:#eef4fa;font:15px/1.55 system-ui}
main{width:min(400px,90vw);padding:34px;background:#181f27;border:1px solid #323d49;border-radius:16px}
strong{font:600 12px ui-monospace,monospace;letter-spacing:2px;color:#5ae1c3}h1{font-size:25px;margin:15px 0 5px}p{color:#a8b5c2;margin:0 0 22px}
input,button{display:block;width:100%;border-radius:8px;padding:12px;border:1px solid #435360;background:#10151b;color:inherit;margin:6px 0 18px;font:inherit}
button{background:#60e5c2;color:#0d2521;font-weight:650;margin:0;cursor:pointer;border:0}
</style></head><body><main><strong>● SUIKA / LAB</strong><h1>연구 콘솔 로그인</h1><p>Mac에서 발급한 일회용 코드를 입력하세요.<br>발급 후 2분 동안 유효합니다.</p>
<form action="/session" method="post"><label>접속 코드<input type="password" name="ticket" autocomplete="off" maxlength="32" autofocus required></label><button>로그인</button></form></main></body></html>"""


class Control(Contract):
    idempotency_key: ID


class CommandResponse(Contract):
    accepted: bool
    job_id: ID
    state: State
    status: Status


class Backfill(Contract):
    events: list[Event]
    after_seq: int
    first_available: int | None
    has_more: bool


def create_app(root=ROOT, web=None, ipc=call):
    app = FastAPI(
        title="Merge research runtime",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    auth = Auth(root)
    app.state.auth = auth
    app.state.viewers = 0
    dist = web or PROJECT / "web/dist"
    proc = psutil.Process()
    durations = deque(maxlen=512)
    cpu = [0.0, time.monotonic()]
    proc.cpu_percent()
    prefix = "/api/v1"

    @app.exception_handler(RequestValidationError)
    async def invalid(req, exc):
        return JSONResponse({"detail": "invalid_request"}, 422)

    @app.middleware("http")
    async def gate(req, handler):
        started = time.perf_counter()
        url = req.url.path

        def fail(code, reason):
            return JSONResponse(
                dict(detail=reason),
                status_code=code,
                headers={
                    "Cache-Control": "private, no-store",
                    "X-Content-Type-Options": "nosniff",
                },
            )

        if req.headers.getlist("host") != [auth.host]:
            return fail(403, "host")
        if len(req.scope["query_string"]) > 1024 or len(req.scope["raw_path"]) > 240:
            return fail(400, "length")
        if req.method not in ("GET", "POST", "HEAD"):
            return fail(405, "method")
        if req.method == "POST":
            if req.headers.getlist("origin") != [auth.origin]:
                return fail(403, "origin")
            if req.headers.get("transfer-encoding"):
                return fail(413, "use_fixed_length")
            lengths = req.headers.getlist("content-length")
            if (
                len(lengths) != 1
                or not re.fullmatch(r"[0-9]{1,5}", lengths[0])
                or int(lengths[0]) > 8192
            ):
                return fail(413, "length")
        try:
            if url == "/healthz" and req.method == "GET":
                response = JSONResponse({"ok": True})
            elif url == "/session" and req.method == "POST" and auth.local:
                if not auth.limits.allow("login", 8, 60):
                    return fail(429, "slow_down")
                if (
                    req.headers.get("content-type", "").split(";")[0]
                    != "application/x-www-form-urlencoded"
                ):
                    return fail(415, "form")
                body = await req.body()
                values = parse_qs(body.decode("ascii"), max_num_fields=1)
                code = values.get("ticket", [""])[0]
                sid = auth.consume(code)
                if not sid:
                    return fail(401, "invalid_or_expired")
                response = RedirectResponse("/", 303)
                response.set_cookie(
                    COOKIE,
                    sid,
                    max_age=LIFETIME,
                    secure=not auth.local,
                    httponly=True,
                    samesite="strict",
                    path="/",
                )
            else:
                if not auth.limits.allow("all", 1200, 60):
                    return fail(429, "rate_limit")
                identity = await run_in_threadpool(auth.identity, req)
                if not identity:
                    if url == "/" and auth.local and req.method == "GET":
                        response = HTMLResponse(LOGIN, 200)
                    else:
                        return fail(401, "authentication_required")
                else:
                    if req.method == "POST":
                        if not auth.can_control(req, identity):
                            return fail(403, "forbidden")
                        if not auth.limits.allow("mutations", 30):
                            return fail(429, "rate_limit")
                        if (
                            req.headers.get("content-type", "").split(";")[0]
                            != "application/json"
                        ):
                            return fail(415, "json")
                        if len(await req.body()) > 8192:
                            return fail(413, "length")
                    req.state.identity = identity
                    response = await handler(req)
        except (FileNotFoundError, KeyError):
            return fail(404, "not_found")
        except PermissionError:
            return fail(403, "not_shared")
        except (ValueError, ValidationError, TypeError):
            return fail(422, "invalid")
        except (OSError, sqlite3.Error):
            return fail(503, "temporarily_unavailable")
        response.headers.update(
            {
                "Content-Security-Policy": f"default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self' {'ws' if auth.local else 'wss'}://{auth.host}; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'",
                "X-Content-Type-Options": "nosniff",
                # Form navigations need a non-opaque Origin for the same-site POST.
                "Referrer-Policy": "same-origin",
                "X-Frame-Options": "DENY",
                "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
                "Cache-Control": "private, max-age=3600"
                if url.startswith("/assets/")
                else "private, no-store",
            }
        )
        durations.append(1000 * (time.perf_counter() - started))
        return response

    def command(req, action, payload):
        if req.headers.get("idempotency-key") != payload["idempotency_key"]:
            raise HTTPException(422, "idempotency_key_required")
        try:
            result = ipc(action, payload, actor=req.state.identity.subject)
        except Blocked as exc:
            raise HTTPException(503, str(exc))
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        except (ValueError, TypeError):
            raise HTTPException(422, "invalid_command")
        return dict(
            accepted=True, job_id=result["job_id"], state=result["state"], status=result
        )

    @app.get(prefix + "/health")
    def health(req: Request):
        now = time.monotonic()
        if now - cpu[1] > 1:
            cpu[:] = [proc.cpu_percent(), now]
        with reader(root) as db:
            sampled, _ = last_event(db, "resource")
        return dict(
            connected=bool(sampled and time.time() - sampled < 10),
            auth="ssh" if auth.local else "cloudflare_access",
            role=req.state.identity.role,
            csrf=auth.csrf(req.state.identity),
            expires=req.state.identity.expires,
            stop_latched=BLOCK.exists(),
            schema_version=1,
            viewers=app.state.viewers,
            rss=proc.memory_info().rss,
            cpu_one_core=cpu[0],
            api_p95_ms=sorted(durations)[int((len(durations) - 1) * 0.95)]
            if durations
            else None,
        )

    @app.post(prefix + "/logout")
    def logout(req: Request):
        auth.revoke(req.state.identity)
        response = JSONResponse({"local": auth.local})
        response.delete_cookie(COOKIE, path="/")
        return response

    @app.get(prefix + "/openapi.json")
    def schema():
        return app.openapi()

    @app.get(prefix + "/overview")
    def home():
        with reader(root) as db:
            return overview(db)

    @app.get(prefix + "/experiments")
    def study_delta(
        since: int = Query(0, ge=0, le=2**53 - 1),
        limit: int = Query(160, ge=1, le=200),
        before: int = Query(0, ge=0, le=2**53 - 1),
    ):
        if before and since:
            raise HTTPException(422, "choose_one_cursor")
        with reader(root) as db:
            return experiments(db, since, limit, before)

    def strategy_view(req, fn, *args):
        if req.state.identity.role != "operator":
            raise PermissionError("operator only")
        with reader(root) as db:
            return fn(db, *args)

    @app.get(prefix + "/strategy")
    def campaign(
        req: Request,
        limit: int = Query(160, ge=1, le=200),
        before: int = Query(2**53 - 1, ge=1, le=2**53 - 1),
    ):
        return strategy_view(req, strategy.listing, limit, before)

    @app.get(prefix + "/strategy/{job_id}")
    def campaign_job(req: Request, job_id: ID):
        return strategy_view(req, strategy.details, job_id)

    @app.get(prefix + "/strategy/{job_id}/replay")
    def campaign_replay(req: Request, job_id: ID, offset: int = Query(0, ge=0, le=599)):
        return strategy_view(req, strategy.replay, job_id, offset)

    @app.get(prefix + "/profiles")
    def profiles(compact: bool = False):
        configs = []
        for r in recipes():
            data = r | {"inputs": input_kinds(r)}
            if compact and "study" in data["options"]:
                data["options"] = {
                    k: v for k, v in data["options"].items() if k != "study"
                }
            configs.append(data)
        return dict(
            configs=configs,
            caps=dict(
                cpu=8,
                gpu=1,
                rss=5 << 30,
                tree=8 << 30,
                driver=6 << 30,
                disk_reserve=20 << 30,
                mps_fraction=0.4,
                queue=32,
                warning_samples=3,
                wall_seconds=3600,
            ),
        )

    @app.get(prefix + "/highlights")
    def highlights():
        out = {}
        with reader(root) as db:
            for name, kind, metric in (
                ("vision", "perception_eval", "f1"),
                ("planning", "mcts_benchmark", "score_mean"),
                ("policy", "rl_eval", "score_mean"),
            ):
                rows = db.db.execute(
                    """
                    select j.id from jobs j join requests r on j.id=r.id
                    where j.state='succeeded' and json_extract(r.body,'$.job_type')=?
                    order by r.rowid desc limit 25""",
                    (kind,),
                )
                for row in rows:
                    v = job_summary(db, row[0])
                    if metric in v.get("result", {}):
                        out[name] = v
                        break
        return out

    @app.get(prefix + "/catalog")
    def catalog():
        with reader(root) as db:
            return [
                dict(row)
                for row in db.db.execute("""
                select a.id,a.job,a.kind,a.bytes,a.hash,json_extract(r.body,'$.config_id') as config_id,
                    json_extract(r.body,'$.seed') as seed from artifacts a
                join jobs j on a.job=j.id join requests r on j.id=r.id
                where j.state='succeeded' and a.kind in
                ('actor','vision-model','search-model','vision-dataset','search-dataset','noise-profile','policy-bundle')
                order by a.rowid desc limit 300""")
            ]

    @app.get(prefix + "/audit")
    def audit(before: int = Query(2**53 - 1, ge=1, le=2**53 - 1)):
        with reader(root) as db:
            return [
                dict(row)
                for row in db.db.execute(
                    """
                select seq,at,actor,action,job,old_state,new_state,ok,reason from audit
                where seq < ? order by seq desc limit 60""",
                    (before,),
                )
            ]

    @app.get(prefix + "/jobs")
    def jobs(
        state: State | None = None,
        group: Literal["vision", "planning", "policy", "bench"] | None = None,
        q: str = Query("", max_length=64, pattern="^[a-zA-Z0-9_-]*$"),
        cursor: int = Query(0, ge=0, le=100000),
        limit: int = Query(40, ge=1, le=100),
    ):
        with reader(root) as db:
            if q or group:
                kinds = {
                    "vision": (
                        "perception_train",
                        "perception_eval",
                        "perception_capture",
                    ),
                    "planning": (
                        "mcts_benchmark",
                        "mcts_rollout",
                        "policy_eval",
                        "expert_iteration",
                    ),
                    "policy": (
                        "rl_train",
                        "rl_eval",
                        "policy_train",
                        "policy_eval",
                        "expert_iteration",
                        "imitation_train",
                        "policy_export",
                        "policy_closed_loop_eval",
                        "mcts_benchmark",
                    ),
                    "bench": (
                        "mcts_benchmark",
                        "perception_capture",
                        "perception_train",
                        "rl_train",
                        "profile_capture",
                        "test",
                    ),
                }
                args = []
                predicates = []
                if state:
                    args.append(state)
                    predicates.append("j.state=?")
                if q:
                    args.extend([q.lower(), q.lower()])
                    predicates.append(
                        "(instr(lower(j.id),?) or instr(lower(json_extract(r.body,'$.config_id')),?))"
                    )
                if group:
                    args.extend(kinds[group])
                    predicates.append(
                        "json_extract(r.body,'$.job_type') in ("
                        + ",".join("?" for _ in kinds[group])
                        + ")"
                    )
                ids = [
                    r[0]
                    for r in db.db.execute(
                        "select j.id from jobs j join requests r on j.id=r.id where "
                        + " and ".join(predicates)
                        + " order by r.rowid desc limit ? offset ?",
                        (*args, limit + 1, cursor),
                    )
                ]
            else:
                ids = db.ids((state,) if state else (), limit + 1, cursor)
            return dict(
                items=[job_summary(db, j) for j in ids[:limit]],
                next_cursor=cursor + limit if len(ids) > limit else None,
            )

    @app.get(prefix + "/jobs/{job_id}")
    def job(job_id: ID):
        with reader(root) as db:
            return job_summary(db, job_id, True)

    @app.post(prefix + "/jobs", status_code=202, response_model=CommandResponse)
    def submit(req: Request, form: Selection):
        return command(req, "submit", form.model_dump())

    @app.post(
        prefix + "/jobs/{job_id}/{action}",
        status_code=202,
        response_model=CommandResponse,
    )
    def control(
        req: Request,
        job_id: ID,
        action: Literal["pause", "resume", "stop", "retry"],
        form: Control,
    ):
        return command(req, action, form.model_dump() | dict(job_id=job_id))

    @app.get(prefix + "/jobs/{job_id}/logs")
    def logs(
        job_id: ID,
        cursor: int | None = Query(None, ge=0, le=1 << 32),
        limit: int = Query(60, ge=1, le=160),
    ):
        with reader(root) as db:
            db.request(job_id)
        return tail(
            confined(run_dir(job_id, root), "console.log"),
            cursor or 0,
            limit,
            last=cursor is None,
        )

    @app.get(prefix + "/runs/{run_id}/metrics")
    def timeseries(
        run_id: ID,
        names: str = Query("", max_length=500),
        since: float | None = Query(None, alias="from", ge=0),
        until: float | None = Query(None, alias="to", ge=0),
        resolution: int = Query(0, ge=0, le=86400),
        limit: int = Query(300, ge=1, le=600),
        kind: Literal["progress", "metric", "resource"] | None = None,
    ):
        wanted = set(names.split(",")) if names else set()
        if len(wanted) > 32 or not all(
            re.fullmatch("[a-zA-Z0-9_-]{1,64}", k) for k in wanted
        ):
            raise ValueError("names")
        end = until if until is not None else time.time()
        with reader(root) as db:
            return history(
                db,
                run_id,
                wanted,
                since if since is not None else end - 86400,
                end,
                resolution,
                limit,
                kind,
            )

    @app.get(prefix + "/runs/{run_id}/artifacts")
    def artifacts(run_id: ID):
        with reader(root) as db:
            db.request(run_id)
            return db.artifacts(run_id)

    @app.get(prefix + "/artifacts/{artifact_id}")
    def artifact(artifact_id: ID):
        with reader(root) as db:
            data, mime = verified_file(db, artifact_id)
        response = Response(data, media_type=mime)
        if mime == "text/csv":
            response.headers["Content-Disposition"] = (
                'attachment; filename="profile.csv"'
            )
        return response

    @app.get(prefix + "/mcts/{run_id}/roots")
    def replay(
        run_id: ID,
        episode: int = Query(0, ge=0, le=1),
        step: int | None = Query(None, ge=0, le=511),
    ):
        with reader(root) as db:
            return roots(db, run_id, episode, step)

    @app.get(prefix + "/events", response_model=Backfill)
    def events(after_seq: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=200)):
        with reader(root) as db:
            arr = db.events(after_seq, limit + 1)
            return dict(
                events=arr[:limit],
                after_seq=after_seq,
                first_available=db.db.execute("select min(seq) from events").fetchone()[
                    0
                ],
                has_more=len(arr) > limit,
            )

    @app.websocket("/ws/v1/events")
    async def stream(ws: WebSocket, after_seq: int = Query(0, ge=0, le=2**53 - 1)):
        if (
            ws.headers.getlist("origin") != [auth.origin]
            or app.state.viewers >= 8
            or not auth.limits.allow("ws", 48)
        ):
            return await ws.close(code=1008)
        ident = await run_in_threadpool(auth.identity, ws)
        if not ident:
            return await ws.close(code=1008)
        await ws.accept()
        app.state.viewers += 1
        last_check = time.monotonic()
        last_write = 0
        try:
            while True:
                now = time.monotonic()
                if time.time() >= ident.expires or (
                    now - last_check >= 10
                    and ident != await run_in_threadpool(auth.identity, ws)
                ):
                    await ws.close(code=1008)
                    break
                if now - last_check >= 10:
                    last_check = now

                def fetch():
                    with reader(root) as db:
                        return db.events(after_seq, 48)

                batch = await run_in_threadpool(fetch)
                if batch or now - last_write >= 5:
                    if batch:
                        after_seq = batch[-1]["event_id"]
                    # There is no per-client backlog. Read only one small durable page
                    # after the last successful write and bound slow-client latency.
                    await asyncio.wait_for(
                        ws.send_json(dict(events=batch, cursor=after_seq, utc=utc())),
                        timeout=3,
                    )
                    last_write = now
                try:
                    data = await asyncio.wait_for(
                        ws.receive(), timeout=0.15 if len(batch) == 48 else 0.9
                    )
                    if data["type"] == "websocket.disconnect":
                        break
                    if data.get("text") != "ping":
                        await ws.close(code=1008)
                        break
                except asyncio.TimeoutError:
                    pass
        except (
            WebSocketDisconnect,
            RuntimeError,
            TimeoutError,
            OSError,
            sqlite3.Error,
        ):
            pass
        finally:
            app.state.viewers -= 1

    @app.get("/")
    def index():
        path = confined(dist, "index.html")
        if not path.is_file():
            raise HTTPException(503, "ui_build_missing")
        return FileResponse(path)

    @app.get("/assets/{name}")
    def asset(name: str):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}\.(js|css|woff2|svg)", name):
            raise HTTPException(404)
        path = confined(dist, "assets/" + name)
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path)

    return app
