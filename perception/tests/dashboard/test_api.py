"""Isolated ASGI tests. No production tickets, processes, network or control actions."""

import hashlib
import json
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from experiment_runtime.contracts import Selection, metric
from experiment_runtime.paths import init, run_dir
from experiment_runtime.scheduler import Scheduler
from experiment_runtime.store import Store
from research_dashboard.api import create_app
from research_dashboard.auth import LOCAL, issue_ticket
from research_dashboard.read import verified_file


@pytest.fixture()
def root(tmp_path):
    tmp_path.chmod(0o700)
    init(tmp_path)
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("test dashboard")
    db = Store(tmp_path)
    with db.atomic():
        db.event(None, "resource", {"pressure": metric("normal", "state")})
    db.close()
    return tmp_path


@contextmanager
def session(root):
    def command(action, payload, actor):
        db = Store(root)
        try:
            return Scheduler(db).dispatch(action, payload, actor)
        finally:
            db.close()

    app = create_app(root, root / "web", command)
    with TestClient(app, base_url=LOCAL, client=("127.0.0.1", 43218)) as c:
        yield c, app


def login(c, root):
    h = {"origin": LOCAL}
    code = issue_ticket(root)
    reply = c.post("/session", data={"ticket": code}, headers=h)
    assert reply.status_code == 200 and reply.text == "test dashboard"
    assert c.post("/session", data={"ticket": code}, headers=h).status_code == 401
    health = c.get("/api/v1/health").json()
    return h | {"x-csrf-token": health["csrf"], "idempotency-key": "once"}


def test_auth(root):
    with session(root) as (c, app):
        assert c.get("/healthz").json() == {"ok": True}
        assert c.get("/").headers["referrer-policy"] == "same-origin"
        assert (
            c.post(
                "/session", data={"ticket": "x"}, headers={"origin": "null"}
            ).status_code
            == 403
        )
        for target in (
            "jobs",
            "jobs/no/logs",
            "profiles",
            "experiments",
            "strategy",
            "strategy/jcase",
            "strategy/jcase/replay",
            "events",
            "artifacts/no",
            "health",
            "openapi.json",
        ):
            r = c.get("/api/v1/" + target)
            assert r.status_code == 401 and "no-store" in r.headers["cache-control"]
        assert c.get("/healthz", headers={"host": "other.test"}).status_code == 403
        assert c.post("/session", data={"ticket": "no"}).status_code == 403
        with (
            pytest.raises(WebSocketDisconnect),
            c.websocket_connect(
                LOCAL.replace("http", "ws") + "/ws/v1/events", headers={"origin": LOCAL}
            ),
        ):
            pass
        headers = login(c, root)
        assert c.get("/api/v1/strategy").json()["items"] == []
        assert c.get("/api/v1/strategy?limit=201").status_code == 422
        assert c.get("/api/v1/strategy/jcase/replay?offset=-1").status_code == 422
        assert (
            c.get(
                "/api/v1/health", headers={"x-forwarded-for": "127.0.0.1"}
            ).status_code
            == 401
        )
        assert c.get("/api/v1/overview").json()["stale"] is False
        assert (
            "Selection" in c.get("/api/v1/openapi.json").json()["components"]["schemas"]
        )
        assert c.get("/api/v1/catalog").json() == []
        assert c.get("/api/v1/audit").json() == []
        assert c.get("/api/v1/jobs?group=vision&q=cnn").json()["items"] == []
        assert c.get("/api/v1/profiles").json()["caps"]["gpu"] == 1
        assert c.get("/assets/private.map").status_code == 404
        assert c.post("/api/v1/logout", headers=headers, json={}).status_code == 200
        assert c.get("/api/v1/events").status_code == 401


def test_actions(root):
    with session(root) as (c, app):
        headers = login(c, root)
        url = "/api/v1/jobs"
        make = dict(config_id="continuity", idempotency_key="once")
        assert c.post(url, json=make, headers={"origin": LOCAL}).status_code == 403
        assert (
            c.post(
                url, json=make, headers=headers | {"origin": "http://invalid.test"}
            ).status_code
            == 403
        )
        assert (
            c.post(url, json=make | {"shell": "echo test"}, headers=headers).status_code
            == 422
        )
        assert (
            c.post(
                url, json=make | {"limits": {"max_wall_seconds": 9999}}, headers=headers
            ).status_code
            == 422
        )
        assert (
            c.post(
                url, json=make | {"config_id": "../../unknown"}, headers=headers
            ).status_code
            == 422
        )
        assert (
            c.post(
                url, json=make | {"job_type": "unsupported"}, headers=headers
            ).status_code
            == 422
        )
        assert (
            c.post(
                url, json=make | {"resources": {"gpu_slots": 2}}, headers=headers
            ).status_code
            == 422
        )
        assert (
            c.post(url, json=make | {"argv": "a" * 9000}, headers=headers).status_code
            == 413
        )
        reply = c.post(url, json=make, headers=headers)
        assert reply.status_code == 202 and reply.json()["state"] == "queued"
        j = reply.json()["job_id"]
        assert c.post(url, json=make, headers=headers).json()["job_id"] == j
        assert c.post(url, json=make | {"seed": 3}, headers=headers).status_code == 409
        assert c.get(url).json()["items"][0]["job_id"] == j
        assert c.get(url + "/" + j).json()["state"] == "queued"
        assert c.get(url + "?limit=9999").status_code == 422
        assert c.get("/api/v1/runs/" + j + "/metrics").status_code == 200
        d = run_dir(j, root)
        d.mkdir()
        (d / "console.log").write_text(
            "normal\nauthorization: dont-print-me\n<script>test</script>\n"
        )
        r = c.get(f"{url}/{j}/logs")
        assert r.status_code == 200 and "dont-print-me" not in r.text
        post = {"idempotency_key": "stop1"}
        h = headers | {"idempotency-key": "stop1"}
        assert c.post(f"{url}/{j}/pause", headers=h, json=post).status_code == 409
        assert (
            c.post(f"{url}/{j}/stop", headers=h, json=post).json()["state"] == "stopped"
        )
        assert (
            c.post(f"{url}/{j}/stop", headers=h, json=post).json()["state"] == "stopped"
        )
        db = Store(root, readonly=True)
        assert db.db.execute("select count(*) from requests").fetchone()[0] == 1
        assert db.db.execute("select count(*) from audit where ok=0").fetchone()[0] >= 2
        db.close()


def test_origin_resume_expiry(root):
    with session(root) as (c, app):
        login(c, root)
        with (
            pytest.raises(WebSocketDisconnect),
            c.websocket_connect(
                LOCAL.replace("http", "ws") + "/ws/v1/events",
                headers={"origin": "https://elsewhere.test"},
            ),
        ):
            pass
        with c.websocket_connect(
            LOCAL.replace("http", "ws") + "/ws/v1/events", headers={"origin": LOCAL}
        ) as socket:
            first = socket.receive_json()
            assert first["cursor"] == 1
        db = Store(root)
        with db.atomic():
            db.event(None, "resource", {"cpu": metric(34.2, "host %")})
        db.close()
        with c.websocket_connect(
            LOCAL.replace("http", "ws") + "/ws/v1/events?after_seq=1",
            headers={"origin": LOCAL},
        ) as socket:
            assert socket.receive_json()["events"][0]["event_id"] == 2
        assert c.get("/api/v1/events?after_seq=1").json()["events"][0]["event_id"] == 2
        key = next(iter(app.state.auth.sessions))
        app.state.auth.sessions[key] = time.time() - 1
        assert c.get("/api/v1/jobs").status_code == 401


def test_no_access_bypass_and_local_config_change(root):
    with session(root) as (c, app):
        login(c, root)
        (root / "access.json").write_text("{}")
        assert c.get("/api/v1/health").status_code == 401
    with pytest.raises(ValueError):
        create_app(root)


def test_rolling_and_artifact(root):
    db = Store(root)
    with db.atomic():
        j = db.submit(
            Selection(config_id="continuity", idempotency_key="k"), "cli", "0" * 40
        )["job_id"]
        p = run_dir(j, root)
        p.mkdir()
        f = p / "tiny.json"
        f.write_bytes(b"{}")
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        aid = db.add_artifact(j, "labels", "tiny.json", sha, 2, True)
        assert verified_file(db, aid) == (b"{}", "application/json")
        f.write_bytes(b"[]")
        with pytest.raises(PermissionError):
            verified_file(db, aid)
        f.unlink()
        f.symlink_to(root / "web" / "index.html")
        with pytest.raises(ValueError):
            verified_file(db, aid)
        seq = db.event(j, "progress", dict(loss=metric(0.4, "loss")))
        db.db.execute("update events set at=? where seq=?", (time.time() - 90000, seq))
        db.expired(time.time())
        assert db.db.execute("select n from rollup").fetchone()[0] == 1
        assert (
            db.db.execute(
                "select count(*) from events where kind='transition'"
            ).fetchone()[0]
            == 1
        )
    db.close()


def test_readonly_and_login_rate(root):
    with session(root) as (c, app):
        for _ in range(8):
            assert (
                c.post(
                    "/session", data={"ticket": "wrong"}, headers={"origin": LOCAL}
                ).status_code
                == 401
            )
        assert (
            c.post(
                "/session", data={"ticket": "wrong"}, headers={"origin": LOCAL}
            ).status_code
            == 429
        )
        assert not app.state.auth.can_control(None, SimpleNamespace(role="reader"))


def test_study_cursor_and_private_summary(root):
    from experiment_runtime.profiles import RECIPES

    url = "/api/v1/experiments"
    with session(root) as (c, app):
        headers = login(c, root)
        assert c.get(url).json()["items"] == []
        assert c.get(url + "?since=-1").status_code == 422
        assert c.get(url + "?limit=201").status_code == 422
        assert '"study":' not in c.get("/api/v1/profiles?compact=1").text
        recipe = "nm-a00-smoke"
        q = c.post(
            "/api/v1/jobs",
            json=dict(config_id=recipe, idempotency_key="once"),
            headers=headers,
        )
        assert q.status_code == 202
        j = q.json()["job_id"]
        page = c.get(url).json()
        assert page["items"][0]["config"]["budget"] == 4096
        route = url + "?since=" + str(page["cursor"])
        assert c.get(route).json()["items"] == []
        db = Store(root)
        d = run_dir(j, root)
        d.mkdir()
        request = db.request(j)
        meta = dict(
            config_hash=request.config_hash,
            request=request.model_dump(),
            git=request.git_commit,
            resolved=RECIPES[recipe]["options"]["study"],
        )
        info = dict(
            job_id=j,
            elapsed=8,
            result=dict(
                decisions=4096,
                private="/tmp/secret",
                validation=dict(n=3, median_score=10, notes="secret", unauthorized=42),
            ),
        )
        with db.atomic():
            for kind, v in [("manifest", meta), ("result", info)]:
                path = d / (kind + ".json")
                raw = json.dumps(v).encode()
                path.write_bytes(raw)
                db.add_artifact(
                    j, kind, path.name, hashlib.sha256(raw).hexdigest(), len(raw)
                )
            db.db.execute("update jobs set state='succeeded' where id=?", (j,))
            db.event(j, "metric", {"entropy": metric(3.4, "value")}, stage="epoch")
        db.close()
        reply = c.get(route)
        row = reply.json()["items"][0]
        assert row["verified"] and row["evaluation"] == {"n": 3, "median_score": 10}
        assert row["train"] == dict(entropy=3.4, decisions=4096)
        assert all(
            x not in reply.text
            for x in ("secret", "once", "requested_by", "idempotency_key")
        )
        assert c.get(url + "?since=" + str(row["seq"])).json()["items"] == []
        (d / "result.json").write_text('{"result":{"n":12}}')
        broken = c.get(url).json()["items"][0]
        assert not broken["verified"] and broken["evaluation"] == {}
        assert broken["reason"] == "unverified_summary"


def test_screen_summary_identity_uses_camera_and_actor_instead_of_ppo_defaults():
    from experiment_runtime.profiles import RECIPES
    from research_dashboard.experiments import config, evaluation, screen_architecture

    base = config(RECIPES["nm-screen-policy"]["options"]["study"])
    sensor = config(RECIPES["nm-screen-sensor"]["options"]["study"])
    assert base["eval_seed"] == 452923 and base["cohort"] == sensor["cohort"]
    assert (
        base["cohort"] != config(RECIPES["nm-a00-pilot"]["options"]["study"])["cohort"]
    )
    record = dict(
        action_mode="drop_wait",
        architecture=dict(
            head="query", strategy="S2", auxiliary="../path", private="private"
        ),
        windows=360,
        coverage=0.7,
        wait_flip=0.1,
        actor_ms=dict(p95=1.2, p50=float("nan"), p99="unknown", dangerous=1),
        within=None,
    )
    screen_architecture(base, record)
    assert (base["model"], base["strategy"], base["action"], base["reward"]) == (
        "query",
        "S2",
        "drop_wait",
        None,
    )
    assert "private" not in str(base) and "path" not in str(base)
    assert evaluation(record) == dict(
        windows=360, coverage=0.7, wait_flip=0.1, actor_ms_p95=1.2
    )


def test_replay_and_motion_cohorts_do_not_mix_with_normal_training():
    from experiment_runtime.profiles import RECIPES
    from research_dashboard.experiments import config, evaluation

    def view(name):
        return config(RECIPES["nm-" + name]["options"]["study"])

    assert view("screen-guide")["cohort"] == view("screen-recovered")["cohort"]
    assert view("screen-motion")["cohort"] == view("screen-fields")["cohort"]
    assert (
        len(
            {
                view(s)["cohort"]
                for s in (
                    "screen-guide",
                    "screen-sensor",
                    "screen-motion",
                    "late-fit",
                    "web-audit",
                )
            }
        )
        == 5
    )
    assert view("web-audit")["eval_seed"] == 28131
    assert view("web-audit")["observation"] == "rgb_replay"
    assert view("audit-late")["split"] == "train"
    assert view("audit-late")["eval_seed"] is None
    assert view("late-fit")["eval_seed"] == 949339
    assert evaluation(
        dict(eligible=False, tier10_f1=0.816, late_f1=0.97, secret="no")
    ) == dict(eligible_fit=0, tier10_f1=0.816, late_f1=0.97)
    assert evaluation(
        dict(motion_masked=dict(identical=0.5, delta_x=0.1, episodes=[1, 2]))
    ) == dict(motion_identical=0.5, motion_delta_x=0.1)


def test_history_before_is_exclusive_and_does_not_hide_later_updates(root):
    url = "/api/v1/experiments"
    with session(root) as (c, _):
        assert c.get(url + "?before=50").status_code == 401
        headers = login(c, root)
        # Curriculum requires a sealed dataset. A missing one must not add a row.
        assert (
            c.post(
                "/api/v1/jobs",
                headers=headers,
                json={"config_id": "nm-c01-pilot", "idempotency_key": "once"},
            ).status_code
            == 422
        )
        for i, key in enumerate(("nm-a00-pilot", "nm-h03-pilot", "nm-w01a-pilot")):
            nonce = f"job{i}"
            response = c.post(
                "/api/v1/jobs",
                headers=headers | {"idempotency-key": nonce},
                json={"config_id": key, "idempotency_key": nonce},
            )
            assert response.status_code == 202, key
        assert c.get(url + "?since=1&before=3").status_code == 422
        assert c.get(url + "?before=-1").status_code == 422
        recent = c.get(url + "?limit=2").json()
        assert recent["truncated"] and not recent["more"]
        early = c.get(url + f"?before={recent['items'][-1]['seq']}&limit=2").json()
        assert [r["name"] for r in recent["items"] + early["items"]] == [
            "nm-w01a-pilot",
            "nm-h03-pilot",
            "nm-a00-pilot",
        ]
        assert not early["truncated"] and not early["more"]
        assert c.get(url + f"?since={recent['cursor']}").json()["items"] == []
        for row in early["items"]:
            assert "inputs" not in row and "artifacts" not in row
        oldest = early["items"][0]["id"]
        assert (
            c.post(
                f"/api/v1/jobs/{oldest}/stop",
                headers=headers | {"idempotency-key": "stop1"},
                json={"idempotency_key": "stop1"},
            ).json()["state"]
            == "stopped"
        )
        updated = c.get(url + f"?since={recent['cursor']}").json()
        assert [r["id"] for r in updated["items"]] == [oldest]
        assert updated["cursor"] > recent["cursor"]
        assert updated["items"][0]["state"] == "stopped"
