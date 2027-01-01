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
            distinct_targets=427,
            placement_00=15,
            placement_16=654321,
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
        # A numerical summary survives subsequent per-drop progress reports.
        db.db.execute(
            "insert into events(job,at,kind,body) values(?,?,?,?)",
            (
                "private-job-4",
                102,
                "progress",
                json.dumps(
                    dict(
                        stage="web_rgb",
                        metrics={
                            k: dict(value=v)
                            for k, v in dict(errors=0, done=1, score_mean=950).items()
                        },
                    )
                ),
            ),
        )
        b = collect(tmp_path / "jobs.sqlite3")
        assert b"private" not in b and b"12345678910" not in b
        data = json.loads(b)
        assert set(data["results"]) == {"rgb"}
        assert data["results"]["rgb"]["score_mean"] == 900
        assert len(data["active"]) == 1 and data["active"][0]["score"] == 200
        assert "end_to_end_ms" not in data["active"][0]
        assert data["active"][0]["completed_mean"] == 950
        assert data["results"]["rgb"]["placement_00"] == 15
        assert "placement_16" not in data["results"]["rgb"]
        assert "placement_00" not in data["recent"][0]
        insert(
            7,
            "web-film-preview",
            "succeeded",
            dict(
                score=1802,
                verified_decisions=187,
                first_decision=1,
                video_seconds=217.84,
                seed=987654321,
            ),
        )
        insert(8, "web-film-clip", "succeeded", dict(score=2345, first_decision=4))
        db.db.execute(
            "update jobs set state='failed',reason='warning_pressure',updated=150 where id='private-job-4'"
        )
        revised = json.loads(collect(tmp_path / "jobs.sqlite3"))
        assert revised["suspended"] == {
            "at": 150,
            "completed": 1,
            "completed_mean": 950,
            "total": 20,
        }
        insert(9, "web-ppo-mps-long", "failed", dict())
        db.db.execute(
            "update jobs set reason='warning_pressure',updated=151,progress=? where id='private-job-9'",
            (json.dumps(dict(done=2048, total=1001472, unit="decisions")),),
        )
        paired = json.loads(collect(tmp_path / "jobs.sqlite3"))["suspended"]
        assert paired["completed"] == 1 and paired["decisions"] == 2048
        db.db.execute("update jobs set updated=290 where id='private-job-9'")
        assert (
            "completed"
            not in json.loads(collect(tmp_path / "jobs.sqlite3"))["suspended"]
        )
        assert revised["results"]["film"]["score"] == 1802
        assert "seed" not in revised["results"]["film"]
        for i in range(10, 20):
            key = "web-ppo-mps-neighbors-noise-long" if i == 19 else "web-ppo-mps-long"
            insert(i, key, "succeeded", dict(decisions=1_001_472))
            db.db.execute(
                "insert into events(job,at,kind,body) values(?,?,?,?)",
                (
                    f"private-job-{i}",
                    100 + i,
                    "metric",
                    json.dumps(
                        dict(
                            stage="epoch",
                            metrics={
                                k: dict(value=x)
                                for k, x in dict(
                                    decisions=1_001_472,
                                    episodes=2,
                                    score_sum=2 * i,
                                    total_episodes=6000,
                                    seed=12345678910,
                                    actions=[1, 2, 3],
                                    owner="private-user",
                                ).items()
                            },
                        )
                    ),
                ),
            )
        insert(20, "web-ppo-mps-neighbors-pilot", "running", {})
        raw = collect(tmp_path / "jobs.sqlite3")
        public = json.loads(raw)
        assert (
            b"private" not in raw
            and b"12345678910" not in raw
            and b'"actions"' not in raw
        )
        assert public["training_mode"] == "neighbors" and not public["training"]
        records = public["completed_training"]
        assert [row["recent_score"] for row in records] == list(range(19, 13, -1))
        assert (
            records[0]["mode"] == "neighbors_noise" and records[1]["mode"] == "surface"
        )
        assert all("training_peak" not in x for x in records)
        db.db.execute("update jobs set state='stopped' where state='running'")
        insert(21, "nm-t01-pilot", "running", dict(seed=987654))
        insert(22, "nm-untrusted-pilot", "queued", dict())
        insert(23, "nm-a03-confirm", "queued", dict())
        data = collect(tmp_path / "jobs.sqlite3")
        public = json.loads(data)
        assert public["training_mode"] == "wait" and public["queued"] == 1
        assert b"nm-" not in data and b"private" not in data and b"987654" not in data
        db.db.execute("update jobs set state='stopped' where state='running'")
        insert(24, "nm-o03-smoke", "running", dict(seed=456123))
        insert(25, "nm-o04-smoke", "queued", dict())
        insert(26, "nm-noise-s02-pilot", "queued", dict())
        insert(27, "nm-clean-pilot", "queued", dict())
        insert(28, "nm-p-test", "queued", dict())
        data = collect(tmp_path / "jobs.sqlite3")
        public = json.loads(data)
        assert public["training_mode"] == "optimization" and public["queued"] == 3
        assert b"456123" not in data and b"nm-" not in data
        for i, (variant, label) in enumerate(
            [
                ("a00p", "pooled"),
                ("a01s", "set_surface"),
                ("a02s", "attention_surface"),
                ("a03s", "query_surface"),
                ("a04s", "graph_surface"),
                ("l01", "flanks"),
                ("l02", "profile"),
                ("v01", "value_surface"),
                ("w03d", "horizon"),
                ("t02", "timed"),
                ("t03", "wait_bias"),
            ],
            29,
        ):
            db.db.execute("update jobs set state='stopped' where state='running'")
            insert(i, f"nm-{variant}-pilot", "running", dict(seed=456123))
            data = collect(tmp_path / "jobs.sqlite3")
            assert json.loads(data)["training_mode"] == label
            assert b"456123" not in data and b"nm-" not in data

        db.db.execute("update jobs set state='stopped' where state='running'")
        insert(50, "nm-a00s-smoke", "queued", {})
        insert(51, "nm-a01p-pilot", "queued", {})
        insert(52, "nm-a04s-confirm", "queued", {})
        insert(53, "nm-a00p-smoke", "queued", {})
        insert(54, "nm-a02s-pilot", "queued", {}, "independent64")
        insert(55, "nm-mps-check", "queued", dict(score=58912), "independent64")
        assert json.loads(collect(tmp_path / "jobs.sqlite3"))["queued"] == 6
        db.db.execute("update jobs set state='running' where id='private-job-55'")
        raw = collect(tmp_path / "jobs.sqlite3")
        assert json.loads(raw)["active"][0]["kind"] == "study_check"
        assert b"58912" not in raw and b"private" not in raw and b"nm-" not in raw
        for i, steps in enumerate((999424, 997376), 56):
            insert(i, "nm-a00-long", "succeeded", dict(decisions=steps))
            db.db.execute(
                "insert into events(job,at,kind,body) values(?,?,?,?)",
                (
                    f"private-job-{i}",
                    100 + i,
                    "metric",
                    json.dumps(
                        dict(
                            stage="epoch",
                            metrics=dict(
                                decisions=dict(value=steps),
                                episodes=dict(value=2),
                                score_sum=dict(value=2400),
                            ),
                        )
                    ),
                ),
            )
        records = json.loads(collect(tmp_path / "jobs.sqlite3"))["completed_training"]
        assert records[0]["decisions"] == 999424 and records[0]["recent_score"] == 1200
        assert all(r["decisions"] != 997376 for r in records)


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


def test_training_average_weights_games_and_avoids_duplicate_telemetry(tmp_path):
    from research_dashboard.public import training_progress

    with closing(Store(tmp_path)) as db:
        for decisions, games, score in [(10, 4, 400), (20, 9, 450), (20, 1, 300)]:
            metrics = dict(
                decisions=decisions,
                episodes=games,
                score_sum=score,
                samples_s=500,
                seed=200,
                training_peak=330,
                top_tier_games=0,
                total_episodes=5,
                errors=0,
            )
            db.db.execute(
                "insert into events(job,at,kind,body) values(?,?,?,?)",
                (
                    "training",
                    decisions,
                    "metric",
                    json.dumps(
                        dict(
                            stage="epoch",
                            metrics={k: dict(value=x) for k, x in metrics.items()},
                        )
                    ),
                ),
            )
        assert training_progress(db.db, "training") == dict(
            decisions=20,
            total_episodes=5,
            errors=0,
            recent_games=5,
            recent_score=140,
            samples_s=500,
            training_peak=330,
            top_tier_games=0,
        )
        assert training_progress(db.db, "missing") == {}
