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


def test_classic_live_batch_matches_web_steps_rewards_and_restore():
    from merge_sim import BatchSimulator
    from merge_sim.web_session import WebSession

    seeds = [402, 905, 294, 69]
    batch = BatchSimulator(len(seeds), CONFIG, workers=4)
    envs = [Simulator(CONFIG) for _ in seeds]
    sessions = [WebSession(CONFIG, seed) for seed in seeds]
    batch.reset(seeds)
    for env, seed in zip(envs, seeds, strict=True):
        env.reset(seed)
    first = batch.state_hashes()
    for choices, hold in [([0, 0, 512, 255], 16), ([0] * 4, 51), ([0] * 3, 16)]:
        with pytest.raises((ValueError, IndexError)):
            batch.step_classic(choices, hold)
        assert batch.state_hashes() == first
    rng = np.random.default_rng(42)
    for j in range(24):
        choices = rng.integers(0, 512, len(seeds)).tolist()
        hold = (0, 1, 16, 41)[j % 4]
        bo, br, bt, bu, bi = batch.step_classic(choices, hold)
        for i, (env, web_session, bin_id) in enumerate(
            zip(envs, sessions, choices, strict=True)
        ):
            origin = env.score
            ob, r, t, u, info = env.step_classic(bin_id, hold)
            assert (r, t, u) == (br[i], bt[i], bu[i])
            assert r == env.score - origin
            assert not (u or t)
            for key, v in ob.items():
                np.testing.assert_array_equal(bo[key][i], v)
            assert bi[i]["total_physics_ticks"] == info["total_physics_ticks"]
            x = env.action_position(bin_id)
            web_session.command({"command": "aim", "aim": x})
            web_session.command({"command": "drop", "action": bin_id, "position": x})
            count = info["physics_ticks"]
            while count:
                n = min(count, 32)
                web_session.command({"command": "advance", "ticks": n})
                count -= n
            assert web_session.env.can_drop()
            assert web_session.env.score == env.score
            for key, v in ob.items():
                np.testing.assert_array_equal(web_session.env.observe()[key], v)
        assert batch.state_hashes() == [e.state_hash() for e in envs]
    tail = envs[0].clone("exact")
    for env in [tail, envs[0]]:
        env.step_classic(511, 16)
    assert tail.state_hash() == envs[0].state_hash()
