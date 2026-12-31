"""Single-player Classic. Fixtures use public inputs, never a physics state override."""

import json
from pathlib import Path

import pytest

from merge_sim import Simulator, Snapshot
from merge_sim.replay import parse, verify
from merge_sim.web import ClientError, WebSession, WebServer


CONFIG = Path(__file__).resolve().parents[2] / "configs" / "steam-classic.json"
CENTER = 3.104
SEQUENCE = [0, 3, 2, 3, 1, 3, 1, 3, 1]


@pytest.fixture(scope="module", autouse=True)
def check_engine():
    try:
        Simulator(CONFIG)
    except RuntimeError as exc:
        if "MERGE_SIM_PHYSX=ON" in str(exc):
            pytest.skip("PhysX was disabled for this build")
        raise


def test_seed_and_controller():
    env = Simulator(CONFIG)
    assert env.is_classic and env.engine == "PhysX 4.1.2"
    assert env.physics_hz == 50
    assert env.action_position(0) == pytest.approx(CENTER - 2.66)
    assert env.action_position(63) == pytest.approx(CENTER + 2.5)
    assert env.player_position(CENTER, -1, .125) == pytest.approx(CENTER - .5)
    assert env.player_position(CENTER, 1, 12) == env.action_position(63)
    for params in [(float("nan"), 0, 0), (0, -2, 1), (0, 0, -.01)]:
        with pytest.raises(ValueError):
            env.player_position(*params)
    env.reset(42)
    for i, token in enumerate([3, 0, 2, 0, 2, 0, 0, 2, 2, 4]):
        assert env.render_state()["current_token"] == token
        env.step(i * 11 % 64)
        assert env.can_drop() and not env.decision_active()


def drop(game, x=960):
    return game.command({"command": "drop", "action": 31, "position": CENTER + (x - 960) / 108})


def frame(game, n):
    return game.command({"command": "frame", "ticks": n})


def test_drop_is_gated_by_contact_and_replay_keeps_updates(tmp_path):
    game = WebSession(CONFIG, 42, SEQUENCE)
    initial = game.state()
    assert initial["can_drop"] and initial["show_preview"]
    assert (initial["current_token"], initial["next_token"]) == (0, 3)
    falling = drop(game)
    assert not falling["can_drop"] and falling["current_token"] is None
    frame(game, 14)
    fall = frame(game, 16)
    assert fall["physics_ticks"] == 30 and not fall["show_preview"]
    assert fall["objects"][0]["y"] == pytest.approx(4.364343, abs=.00001)
    assert not frame(game, 14)["can_drop"]
    with pytest.raises(ClientError):
        drop(game)
    landed = frame(game, 1)
    assert landed["can_drop"] and landed["active"] and landed["show_preview"]
    assert (landed["current_token"], landed["next_token"]) == (3, 2)
    assert landed["objects"][0]["landed"]
    drop(game, 773)
    final = game.command({"command": "step"})
    assert final["turn"] == 2 and final["active"] and final["can_drop"]

    replay = game.command({"command": "export"})["text"]
    rows = [json.loads(line) for line in replay.splitlines()]
    assert rows[0]["engine"] == "PhysX 4.1.2"
    assert rows[1]["frame_steps"] == [[0, 14], [14, 16], [30, 14]]
    path = tmp_path / "two.jsonl"
    path.write_text(replay, encoding="utf-8")
    env = Simulator(CONFIG, debug_events=True)
    env.set_public_opening_tokens(SEQUENCE)
    assert verify(path, env) == 2
    assert env.state_hash() == game.env.state_hash()
    game.command({"command": "load", "text": replay})
    for expected in (landed, final):
        view = game.command({"command": "step"})
        assert view["replay"]["error"] is None
        assert view["objects"] == expected["objects"]
        assert view["total_ticks"] == expected["total_ticks"]


def test_recorded_chain_and_snapshot():
    game = WebSession(CONFIG, 42, SEQUENCE)
    for x, ticks in [(960, 523), (773, 173), (1144, 150), (773, 120), (1040, 130), (883, 4137)]:
        drop(game, x)
        game.advance(ticks)
        assert game.env.can_drop()
    assert game.state()["score"] == "10"
    drop(game, 1085)
    game.advance(43)
    merger = frame(game, 9)
    assert merger["score"] == "13" and merger["physics_ticks"] == 52
    (visual,) = merger["eliminating"]
    assert visual["first"]["type"] == visual["second"]["type"] == 1
    ids = {o["id"]: o["type"] for o in merger["objects"]}
    assert visual["first"]["id"] not in ids and visual["second"]["id"] not in ids
    assert ids[visual["result"]] == 2

    copy = game.env.clone("fast")
    snap = Snapshot.from_bytes(game.env.snapshot().to_bytes())
    chained = frame(game, 10)
    assert chained["score"] == "19" and chained["merge_count"] == 2
    assert [e["points"] for e in chained["merge_effects"]] == [3, 6]
    assert copy.advance_frame(10)
    assert game.env.state_hash() == copy.state_hash()
    copy.restore(snap)
    assert copy.render_state()["eliminating"] == [visual]
    copy.advance_frame(10)
    assert copy.state_hash() == game.env.state_hash()
    assert frame(game, 4)["eliminating"] == []


@pytest.mark.parametrize("value", [0, 18, -7, False, 1.5, "2", None])
def test_invalid_frame_does_not_advance(value):
    game = WebSession(CONFIG, 1)
    drop(game)
    before = game.env.state_hash()
    with pytest.raises(ClientError):
        frame(game, value)
    assert game.env.state_hash() == before


@pytest.mark.parametrize("steps", [[], [[0, 18]], [[-1, 3]], [[2, 4], [5, 2]], [[8, 3]], [[1, True]]])
def test_invalid_replay_frames(steps):
    game = WebSession(CONFIG, 1)
    drop(game)
    frame(game, 10)
    lines = game.command({"command": "export"})["text"].splitlines()
    row = json.loads(lines[1])
    with pytest.raises(ValueError, match="frame"):
        parse([lines[0], json.dumps(dict(row, frame_steps=steps))], game.env)


def test_reported_game_over_and_retry():
    game = WebSession(CONFIG, 42)
    for _ in range(240):
        drop(game)
        end = game.command({"command": "step"})
        if end["termination_reason"]:
            break
    assert end["termination_reason"] == "danger_line"
    assert not end["can_drop"] and not end["show_preview"]
    with pytest.raises(ClientError):
        drop(game)
    new = game.command({"command": "reset", "seed": "1"})
    assert new["score"] == "0" and new["turn"] == 0 and new["can_drop"]
    assert new["best_score"] == end["score"]


def test_classic_assets_and_sessions_are_isolated():
    with WebServer(0, CONFIG) as server:
        assert b'classic.js' in server.assets["/"][0]
        assert b'app.js' in server.assets["/tools"][0]
        assert len(server.assets["/classic/game_background.bc1"][0]) == 1920 * 1080 // 2
        assert "/classic-webgl.js" in server.assets
        assert not any("reference" in name or "recovered" in name
                       for name in server.assets if name.startswith("/classic/"))
        a, b = (server.dispatch("/api/session", None, {}) for _ in range(2))
        server.dispatch("/api/command", a["session"], {"command": "drop", "position": CENTER, "action": 32})
        assert server.dispatch("/api/command", b["session"], {"command": "advance", "ticks": 2})["turn"] == 0


def test_classic_seed_is_chosen_per_tab_and_can_be_pinned(monkeypatch):
    seeds = iter([32, 17])
    monkeypatch.setattr("merge_sim.web.secrets.randbits", lambda _: next(seeds))
    with WebServer(0, CONFIG, seed=None) as server:
        for payload, expected in [({}, "32"), ({"seed": "42"}, "42"), ({}, "17")]:
            assert server.dispatch("/api/session", None, payload)["state"]["seed"] == expected
