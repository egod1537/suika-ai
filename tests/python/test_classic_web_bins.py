import json
from pathlib import Path

import numpy as np
import pytest
from merge_sim import Simulator, web

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "steam-classic-512.json"


def test_default_web_action_resolution_and_replay_compatibility(monkeypatch):
    called = []
    monkeypatch.setattr(web, "main", called.append)
    web.classic_main()
    assert called == [CONFIG.name]
    original = json.loads((CONFIG.parent / "steam-classic.json").read_text())
    assert json.loads(CONFIG.read_text()) == {**original, "action_bins": 512}
    env = Simulator(CONFIG)
    obs, _ = env.reset(1003)
    assert obs["action_mask"].shape == (512,)
    points = np.array([env.action_position(i) for i in range(512)])
    np.testing.assert_allclose(
        points, np.linspace(0.444, 5.604, 512), rtol=0, atol=1e-6
    )
    assert len(np.unique(np.round(960 + 108 * (points - 3.104)))) == 512
    with pytest.raises(IndexError):
        env.action_position(512)
    with web.WebServer(0, CONFIG, seed=17) as server:
        response = server.dispatch("/api/session", None, {})
        session = response["session"]
        state = response["state"]
        assert state["action_bins"] == 512
        assert state["min_x"] == points[0] and state["max_x"] == points[-1]
        for i in (511, 255, 256, 0):
            state = server.dispatch(
                "/api/command", session, dict(command="aim", aim=float(points[i]))
            )
            assert state["player_x"] == points[i]
            state = server.dispatch(
                "/api/command",
                session,
                dict(command="drop", action=i, position=float(points[i])),
            )
            assert state["drop_x"] == points[i]
            while not state["can_drop"] and not state["termination_reason"]:
                state = server.dispatch(
                    "/api/command", session, dict(command="frame", ticks=1)
                )
            assert not state["termination_reason"]
        assert state["turn"] == 4
