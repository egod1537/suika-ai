"""A public request must never be routed to the operator server or the ledger."""

import json
from contextlib import closing

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from experiment_runtime.store import Store
from research_dashboard.public import HOST, Board, collect


def test_only_completed_public_numbers_and_current_progress(tmp_path):
    db = Store(tmp_path)

    def insert(index, config, state, fields, profile="classic512"):
        j = "private-job-" + str(index)
        request = dict(
            profile_id=profile, config_id=config, owner="private-user", seed=12345678910
        )
        db.db.execute(
            "insert into requests values(?,?,?,?,?)",
            (j, j, j, json.dumps(request), 100 + index),
        )
        db.db.execute(
            "insert into jobs(id,state,stage,progress,updated) values(?,?,?,?,?)",
            (
                j,
                state,
                "web_rgb",
                json.dumps(dict(done=1, total=20, unit="episodes")),
                100 + index,
            ),
        )
        event = dict(
            stage="result" if state == "succeeded" else "web_rgb",
            metrics={
                k: {"value": v, "unit": "private-unit"} for k, v in fields.items()
            },
        )
        db.db.execute(
            "insert into events(job,at,kind,body) values(?,?,?,?)",
            (
                j,
                100 + index,
                "metric" if state == "succeeded" else "progress",
                json.dumps(event),
            ),
        )

    with closing(db):
        ok = dict(
            errors=0,
            illegal=0,
            episodes=20,
            terminal=20,
            score_mean=900,
            credentials="private-path",
        )
        insert(1, "web-rgb-cpu-pilot", "succeeded", ok)
        insert(
            2, "web-rgb-mps-pilot", "succeeded", ok | dict(errors=1, score_mean=1200)
        )
        insert(
            3,
            "web-rgb-cpu-smoke",
            "succeeded",
            ok | dict(episodes=1, terminal=1, score_mean=1000),
        )
        insert(
            4,
            "web-rgb-cpu-pilot",
            "running",
            dict(
                score=200,
                decisions=21,
                end_to_end_ms="private-value",
                token="private-token",
            ),
        )
        insert(5, "web-private-unrecognized", "running", dict(score=1050))
        insert(6, "web-actor-validation", "succeeded", ok, "unrelated")
        b = collect(tmp_path / "jobs.sqlite3")
        assert b"private" not in b and b"12345678910" not in b
        data = json.loads(b)
        assert set(data["results"]) == {"rgb"}
        assert data["results"]["rgb"]["score_mean"] == 900
        assert len(data["active"]) == 1 and data["active"][0]["score"] == 200
        assert "end_to_end_ms" not in data["active"][0]


def test_only_four_get_resources(tmp_path):
    board = Board(tmp_path / "no-ledger")
    with TestClient(board, base_url="https://" + HOST) as client:
        for url in ("/", "/style.css", "/app.js"):
            response = client.get(url)
            assert response.status_code == 200 and not response.cookies
            assert "no-store" in response.headers["cache-control"]
            assert (
                "frame-ancestors 'none'" in response.headers["content-security-policy"]
            )
            assert "access-control-allow-origin" not in response.headers
        assert client.head("/").status_code == 200
        assert client.get("/live.json").status_code == 503
        assert client.get("/", headers={"host": "localhost"}).status_code == 421
        for url in (
            "/api/v1/jobs",
            "/session",
            "/docs",
            "/logs",
            "/ws",
            "/live.json?request=1",
            "/%6cive.json",
            "/healthz",
        ):
            assert client.get(url).status_code == 404
        for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
            assert client.request(method, "/").status_code == 405
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws"):
                pass
