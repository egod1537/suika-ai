import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from merge_sim import Simulator
from merge_sim.replay import record
from merge_sim.web import WebServer


def test_browser_api_matches_the_native_simulator(tmp_path):
    with WebServer(0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def post(path, payload, session=None, **headers):
            headers["Content-Type"] = "application/json"
            if session:
                headers["X-Simulator-Session"] = session
            request = Request(base + path, json.dumps(payload).encode(), headers)
            with urlopen(request, timeout=5) as response:
                return json.load(response)

        def command(session, operation, **payload):
            return post("/api/command", {"command": operation, **payload}, session)

        try:
            with urlopen(base, timeout=5) as response:
                assert "합성 시뮬레이터" in response.read().decode()
            with urlopen(base + "/app.js", timeout=5) as response:
                assert response.headers.get_content_type() == "text/javascript"
            for fruit in ("cherry", "watermelon"):
                with urlopen(base + f"/suikagame/{fruit}.png", timeout=5) as response:
                    assert response.headers.get_content_type() == "image/png"
                    assert response.read(8) == b"\x89PNG\r\n\x1a\n"

            first = post("/api/session", {})
            second = post("/api/session", {})
            session = first["session"]
            assert session != second["session"]
            assert first["state"] == second["state"]
            assert command(second["session"], "reset", seed="18446744073709551615")["seed"] == "18446744073709551615"

            expected = Simulator(debug_events=True)
            expected.reset(42)
            with pytest.raises(HTTPError) as invalid:
                command(session, "drop", action=-1)
            assert invalid.value.code == 400
            state = command(session, "tick", action=32)
            assert state["active"] and state["physics_ticks"] == 1
            expected.begin_decision(32)
            expected.tick()
            assert state["objects"] == expected.render_state()["objects"]
            assert command(session, "advance", ticks=3)["physics_ticks"] == 4
            command(session, "step")
            while expected.decision_active():
                expected.tick()
            expected.step(32)
            state = command(session, "step", action=32)
            assert state["objects"] == expected.render_state()["objects"]
            assert state["score"] == str(expected.render_state()["score"])
            assert state["recorded"] == 2

            replay = command(session, "export")["text"]
            replay_session = second["session"]
            loaded = command(replay_session, "load", text=replay)
            assert loaded["replay"]["total"] == 2
            assert command(replay_session, "step")["replay"]["index"] == 1
            played = command(replay_session, "step")
            assert played["replay"] == {"index": 2, "total": 2, "next_action": None, "error": None}
            assert played["objects"] == state["objects"]
            assert command(replay_session, "rewind")["replay"]["index"] == 0

            native_path = tmp_path / "native.jsonl"
            native = Simulator()
            record(native_path, native, 42, [16])
            command(replay_session, "load", text=native_path.read_text(encoding="utf-8"))
            imported = command(replay_session, "step")
            assert imported["replay"]["error"] is None
            assert imported["objects"] == native.render_state()["objects"]

            with pytest.raises(HTTPError) as crossed_origin:
                post("/api/session", {}, Origin="http://example.test")
            assert crossed_origin.value.code == 403
        finally:
            server.shutdown()
            thread.join(timeout=5)
