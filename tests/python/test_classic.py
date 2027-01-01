"""Single-player Classic. Fixtures use public inputs, never a physics state override."""

import json
from pathlib import Path

import pytest

from merge_sim import Simulator, Snapshot
from merge_sim.replay import parse, verify
from merge_sim.viewer import Viewer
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


def test_invalid_opening_preserves_seed_stream_and_snapshot():
    env = Simulator(CONFIG)
    env.set_public_opening_tokens(SEQUENCE)
    env.reset(42)
    env.step(31)
    before = env.snapshot()
    expected = env.clone()
    with pytest.raises(ValueError, match="public_opening_tokens"):
        env.set_public_opening_tokens([11])
    assert env.config_hash == expected.config_hash
    env.restore(before)
    for action in (31, 12, 48):
        env.step(action)
        expected.step(action)
        assert env.state_hash() == expected.state_hash()
    env.reset(42)
    assert env.render_state()["current_token"] == SEQUENCE[0]


@pytest.mark.parametrize("ticks", [0, 9])
def test_live_replay_stops_at_recorded_boundary_and_reports_divergence(tmp_path, ticks):
    game = WebSession(CONFIG, 42)
    drop(game)
    if ticks:
        frame(game, ticks)
    recording = game.export()
    path = tmp_path / "partial.jsonl"
    path.write_text(recording, encoding="utf-8")
    expected = game.env.state_hash()
    env = Simulator(CONFIG, debug_events=True)
    assert verify(path, env) == 1
    assert env.state_hash() == expected
    game.load(recording)
    state = game.command({"command": "step"})
    assert state["replay"]["index"] == 1 and state["replay"]["error"] is None
    assert not state["active"] and not state["can_drop"]
    assert game.env.state_hash() == expected and game.env.decision_active()

    header, row = recording.splitlines()
    invalid = header + "\n" + json.dumps(dict(json.loads(row), score=5000)) + "\n"
    path.write_text(invalid, encoding="utf-8")
    game.load(invalid)
    view = game.command({"command": "step"})
    assert view["replay"]["index"] == 0
    error = view["replay"]["error"]
    assert error == "replay diverged at turn 1 (score)"
    with pytest.raises(ClientError):
        game.begin(None)
    viewer = Viewer(CONFIG, 0, path)
    viewer.begin()
    while viewer.active():
        viewer.tick()
    assert viewer.paused and viewer.message == error and viewer.replay_index == 0
    with pytest.raises(ValueError, match="diverged at turn 1"):
        verify(path, env)
    game.rewind()
    assert game.state()["replay"]["error"] is None
    assert game.state()["can_drop"]


def test_full_board_ends_live_decision_without_an_extra_tick(tmp_path):
    path = tmp_path / "one.json"
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(config, max_observed_objects=1)), encoding="utf-8")
    env = Simulator(path)
    env.begin_desktop_decision_at_position(31, CENTER)
    while not env.can_drop():
        assert env.tick()
    ticks = env.frame_state()["total_ticks"]
    env.begin_desktop_decision_at_position(31, CENTER)
    assert env.is_truncated() and not env.decision_active()
    assert env.frame_state()["total_ticks"] == ticks
    assert env.last_result()[-1]["debug_events"][-1]["kind"] == "object_capacity"
    assert env.clone().state_hash() == env.state_hash()


def test_web_score_is_updated_even_without_reading_a_frame():
    game = WebSession(CONFIG, 42, [0, 0, 2])
    for _ in range(2):
        game.begin(31, CENTER)
        game.advance(60)
    assert game.env.score == game.best_score == 1
    before = game.env.state_hash()
    assert game.state() == game.state()
    assert game.env.state_hash() == before
    game.reset(123)
    assert game.state()["best_score"] == "1"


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
        assert "/classic-webgl.js" in server.assets
        assert not any("reference" in name or "recovered" in name
                       for name in server.assets if name.startswith("/classic/"))
        a, b = (server.dispatch("/api/session", None, {}) for _ in range(2))
        server.dispatch("/api/command", a["session"], {"command": "drop", "position": CENTER, "action": 32})
        assert server.dispatch("/api/command", b["session"], {"command": "advance", "ticks": 2})["turn"] == 0


def test_local_classic_background_is_served():
    # This file is opt-in and ignored by Git. Session isolation above must
    # still run on a clean headless checkout with no private media.
    from merge_sim import web
    asset = Path(web.__file__).parent / "web_assets" / "classic" / "game_background.bc1"
    if not asset.is_file():
        pytest.skip("requires the operator's local background fixture")
    with WebServer(0, CONFIG) as server:
        assert len(server.assets["/classic/game_background.bc1"][0]) == 1920 * 1080 // 2


def test_classic_seed_is_chosen_per_tab_and_can_be_pinned(monkeypatch):
    seeds = iter([32, 17])
    monkeypatch.setattr("merge_sim.web.secrets.randbits", lambda _: next(seeds))
    with WebServer(0, CONFIG, seed=None) as server:
        for payload, expected in [({}, "32"), ({"seed": "42"}, "42"), ({}, "17")]:
            assert server.dispatch("/api/session", None, payload)["state"]["seed"] == expected
