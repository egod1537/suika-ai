import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from merge_sim import BatchSimulator, Simulator, Snapshot
from merge_sim.replay import record, verify
from merge_sim.viewer import Viewer
from merge_sim.web import ClientError, WebServer, WebSession


WEB_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "web-desktop.json"


def test_web_policy_matches_live_drops_at_every_action_bin():
    seeds = [3, 7, 42, 101]
    batch = BatchSimulator(len(seeds), WEB_CONFIG, workers=2)
    batch.reset(seeds)
    games = [WebSession(WEB_CONFIG, seed) for seed in seeds]
    singles = [Simulator(WEB_CONFIG) for _ in seeds]
    for env, seed in zip(singles, seeds):
        env.reset(seed)
    points = 0
    for turn in range(16):
        actions = [(turn * 4 + i) * 17 % 64 for i in range(len(seeds))]
        obs, rewards, ended, truncated, info = batch.step(actions)
        assert not ended.any() and not truncated.any()
        for i, (game, env, action) in enumerate(zip(games, singles, actions)):
            env.begin_decision(action)
            game.begin(action, game.env.action_position(action))
            assert env.render_state()["objects"][-1]["vy"] == 0
            for tick in range(60):
                assert env.tick() == (tick < 59)
            game.advance(60)
            assert game.active() and not env.decision_active()
            assert game.env.can_drop() and env.can_drop()
            live, reward, _, _, _ = game.env.last_result()
            for key in live:
                np.testing.assert_array_equal(obs[key][i], live[key], err_msg=key)
            assert env.render_state()["objects"] == game.state()["objects"]
            assert rewards[i] == reward
            assert info[i]["physics_ticks"] == 60
            assert info[i]["total_physics_ticks"] == (turn + 1) * 60
            assert not info[i]["decision_timeout"]
            assert info[i]["score"] == int(game.state()["score"])
            points += reward
        assert batch.state_hashes() == [env.state_hash() for env in singles]
    assert points > 0


def test_web_cooldown_snapshots_and_mixed_replay(tmp_path):
    game = WebSession(WEB_CONFIG, 42)
    game.begin(10, 1.27)
    game.advance(17)
    assert not game.state()["show_preview"]
    game.advance(1)
    assert game.state()["show_preview"] and not game.state()["can_drop"]
    game.advance(7)  # The original recording rejects a click at 411.7 ms.
    with pytest.raises(ClientError):
        game.begin(32, 3.6)
    assert game.state()["turn"] == 1 and not game.recording
    game.advance(34)
    assert not game.env.legal_actions().any()
    with pytest.raises(RuntimeError):
        game.env.begin_desktop_decision_at_position(32, 3.6)
    game.advance(1)
    assert game.env.legal_actions().all()
    game.advance(13)  # A human can wait past the first legal policy tick.
    game.begin(25, 2.91)
    assert not game.state()["show_preview"]
    game.advance(60)
    restored = Simulator(WEB_CONFIG, debug_events=True)
    restored.restore(Snapshot.from_bytes(game.env.snapshot().to_bytes()))
    assert restored.state_hash() == game.env.state_hash()
    assert restored.can_drop() and restored.decision_active()
    game.begin(63)
    game.advance(60)
    restored.step(63)
    assert restored.state_hash() == game.env.state_hash()
    path = tmp_path / "mixed.jsonl"
    path.write_text(game.command({"command": "export"})["text"], encoding="utf8")
    assert verify(path, Simulator(WEB_CONFIG, debug_events=True)) == 3


def test_web_batch_honors_custom_interval_and_episode_limit(tmp_path):
    cfg = json.loads(WEB_CONFIG.read_text(encoding="utf8"))
    cfg.update(physics_hz=120, minimum_drop_interval=0.25, max_episode_turns=2)
    path = tmp_path / "custom-web.json"
    path.write_text(json.dumps(cfg), encoding="utf8")
    batch = BatchSimulator(1, path, auto_reset=True)
    batch.reset([42])
    assert batch.step([1])[-1][0]["physics_ticks"] == 30
    new_obs, _, _, truncated, info = batch.step([62])
    assert truncated[0] and info[0]["total_physics_ticks"] == 60
    assert not info[0]["final_observation"]["action_mask"].any()
    assert new_obs["action_mask"].all()


def test_terminal_observation_excludes_a_drop_still_waiting_for_release(tmp_path):
    cfg = json.loads(WEB_CONFIG.read_text(encoding="utf8"))
    # The first fruit keeps the danger timer running. It expires on tick
    # two of the next turn, before the second fruit enters the solver.
    cfg.update(danger_line=0.10, danger_line_timeout=0.85, free_fall_timeout=0.10)
    path = tmp_path / "pending-terminal.json"
    path.write_text(json.dumps(cfg), encoding="utf8")
    env = Simulator(path)
    env.reset(42)
    env.step(31)
    obs, reward, ended, truncated, info = env.step(31)
    assert ended and not truncated and info["physics_ticks"] == 2
    assert info["cancelled_drops"] == 1 and reward == 0
    assert not obs["action_mask"].any() and obs["object_mask"].sum() == 1
    fruit, = env.render_state()["objects"]
    assert fruit["id"] == 1
    for mode in ("fast", "exact"):
        restored = env.clone(mode)
        assert restored.state_hash() == env.state_hash()
        assert restored.last_result()[-1] == info

    batch = BatchSimulator(2, path, workers=2, auto_reset=True)
    batch.reset([42, 42])
    batch.step([31, 31])
    reset, rewards, ended, truncated, results = batch.step([31, 31])
    assert ended.all() and not truncated.any() and not rewards.any()
    assert not reset["object_mask"].any() and reset["action_mask"].all()
    for result in results:
        assert result["cancelled_drops"] == 1
        for key in obs:
            np.testing.assert_array_equal(result["final_observation"][key], obs[key])


def test_web_release_delay_does_not_delay_next_input_or_change_on_restore():
    env = Simulator(WEB_CONFIG, debug_events=True)
    env.reset(42)
    env.begin_desktop_decision_at_position(32, 3.6)
    for _ in range(4):
        env.tick()
    copies = [env.clone(mode) for mode in ("fast", "exact")]
    for tick in range(5, 61):
        env.tick()
        for restored in copies:
            restored.tick()
            assert restored.state_hash() == env.state_hash()
        frame = env.render_state()
        fruit, = frame["objects"]
        assert env.can_drop() == (tick >= 60)
        if tick <= 6:
            assert fruit["y"] == frame["drop_height"] and fruit["vy"] == 0
            assert not frame["contacts"]
        if tick == 7:
            assert fruit["vy"] == pytest.approx(-9.0 - 9 / 60, abs=1e-4)
        if tick in (18, 36, 54):
            assert fruit["y"] == pytest.approx({18: 8.72, 36: 5.09, 54: 0.65}[tick], abs=0.05)


def test_web_release_inside_another_fruit_starts_on_top_without_launch_impulse(tmp_path):
    cfg = json.loads(WEB_CONFIG.read_text(encoding="utf8"))
    cfg["minimum_drop_interval"] = 0.01  # Force two releases a single tick apart.
    path = tmp_path / "rapid-web.json"
    path.write_text(json.dumps(cfg), encoding="utf8")
    env = Simulator(path, debug_events=True)
    env.set_public_opening_tokens([1])
    env.reset(42)
    env.begin_desktop_decision_at_position(32, 3.6)
    env.tick()
    env.begin_desktop_decision_at_position(32, 3.6)
    for _ in range(7):
        env.tick()
    frame = env.render_state()
    lower, upper = frame["objects"]
    assert upper["x"] == lower["x"]
    assert upper["y"] - lower["y"] >= sum(frame["radii"][:2])
    assert upper["vy"] == pytest.approx(cfg["gravity"][1] / env.physics_hz)
    assert any(e["kind"] == "drop_position_corrected" for e in env.last_result()[-1]["debug_events"])


def test_web_pending_merge_survives_another_drop_and_both_snapshot_modes(tmp_path):
    # Exercise interrupting a merge even though the regular 1 s interval
    # would make the next input arrive after this particular impact.
    cfg = json.loads(WEB_CONFIG.read_text(encoding="utf8"))
    cfg["minimum_drop_interval"] = 0.30
    path = tmp_path / "pending-merge.json"
    path.write_text(json.dumps(cfg), encoding="utf8")
    env = Simulator(path, debug_events=True)
    env.set_public_opening_tokens([0, 0])
    env.reset(42)
    for x in (3.24, 3.96):
        env.begin_desktop_decision_at_position(32, x)
        for _ in range(2 * env.physics_hz):
            env.tick()
    # The third fruit hits both neighbors on the same tick. Only one pair
    # can consume it, even if a new decision starts before the merge.
    env.begin_desktop_decision_at_position(32, 3.6)
    for _ in range(env.physics_hz):
        env.tick()
        contacts = env.render_state()["contacts"]
        if contacts:
            break
    assert {tuple(sorted((c["first"], c["second"]))) for c in contacts} == {(1, 3), (2, 3)}
    assert env.last_result()[1] == 0
    copies = [env, env.clone("fast"), env.clone("exact")]
    for game in copies:
        game.begin_desktop_decision_at_position(0, game.action_position(0))
        game.tick()
        assert game.last_result()[1] == 0
        game.tick()
        _, reward, _, _, info = game.last_result()
        merge, = info["merge_events"]
        assert merge["tick"] == contacts[0]["tick"] + 2
        assert (merge["first"], merge["second"]) == (1, 3)
        assert reward == info["score"] == 2
        for _ in range(30):
            game.tick()
        assert game.last_result()[-1]["merge_count"] == 1
    assert len({game.state_hash() for game in copies}) == 1


@pytest.mark.parametrize("mirror", [False, True])
def test_web_off_center_impacts_do_not_merge_the_last_pair(mirror):
    env = Simulator(WEB_CONFIG)
    env.set_public_opening_tokens([0, 0, 1, 2, 2, 3, 2, 4])
    env.reset(42)
    width = env.render_state()["board_width"]
    for fraction in (0.42, 0.58, 0.51, 0.48, 0.42, 0.58, 0.51):
        env.begin_desktop_decision_at_position(32, width * (1 - fraction if mirror else fraction))
        for _ in range(93):
            env.tick()
    frame = env.render_state()
    assert frame["score"] == 12
    assert sorted(obj["type"] for obj in frame["objects"]) == [0, 2, 3, 3]

    # The eighth drop should bounce in the gap. Clipping the small fruit
    # here reverses the direction of the following glancing collision.
    for fraction, ticks in ((0.48, 93), (0.42, 66)):
        x = width * (1 - fraction if mirror else fraction)
        env.begin_desktop_decision_at_position(32, x)
        for _ in range(ticks):
            env.tick()
        last = env.render_state()["objects"][-1]
        dx = (last["x"] - x) / width * (-1 if mirror else 1)
        if fraction == 0.48:
            assert abs(dx) < 0.03
        else:
            assert last["type"] == 4 and dx < -0.025


@pytest.mark.parametrize("right", [False, True])
def test_web_impact_between_two_small_fruit_at_wall(right):
    env = Simulator(WEB_CONFIG)
    env.set_public_opening_tokens([0, 2])
    env.reset(42)
    width = env.render_state()["board_width"]
    edge = 63 if right else 0
    for fraction in (0, 0.14, 0.08):
        x = width * (1 - fraction if right else fraction)
        env.begin_desktop_decision_at_position(edge, x if fraction else env.action_position(edge))
        for _ in range(2 * env.physics_hz):
            env.tick()
    frame = env.render_state()
    assert frame["score"] == 0
    outer, inner, large = frame["objects"]
    assert [outer["type"], inner["type"], large["type"]] == [0, 0, 2]
    assert min(outer["x"], inner["x"]) < large["x"] < max(outer["x"], inner["x"])


@pytest.mark.parametrize("action", [0, 63])
def test_web_corner_merge_fits_new_radius_during_growth_and_release(action):
    env = Simulator(WEB_CONFIG, debug_events=True)
    env.reset(42)
    env.begin_desktop_decision_at_position(action, env.action_position(action))
    for _ in range(2 * env.physics_hz):
        env.tick()
    env.begin_desktop_decision_at_position(action, env.action_position(action))
    samples = 0
    for _ in range(2 * env.physics_hz):
        env.tick()
        frame = env.render_state()
        if not frame["score"]:
            continue
        fruit, = frame["objects"]
        radius = frame["radii"][fruit["type"]]
        # Allow Box2D's small contact tolerance once the body becomes dynamic.
        assert radius - 0.005 <= fruit["x"] <= frame["board_width"] - radius + 0.005
        assert fruit["y"] >= radius - 0.005
        samples += 1
    assert samples > env.physics_hz // 2
    merge, = env.last_result()[-1]["merge_events"]
    assert merge["position_corrected"] and merge["result_type"] == 1


@pytest.mark.parametrize("offset", [-0.5, 0.5])
def test_web_grazing_merge_stays_near_the_lower_fruit(offset):
    env = Simulator(WEB_CONFIG)
    env.reset(42)
    center = env.render_state()["board_width"] / 2
    env.begin_desktop_decision_at_position(32, center)
    for _ in range(2 * env.physics_hz):
        env.tick()
    env.begin_desktop_decision_at_position(32, center + offset)
    for _ in range(2 * env.physics_hz):
        env.tick()
        frame = env.render_state()
        if frame["score"]:
            break
    fruit, = frame["objects"]
    assert fruit["type"] == 1
    assert abs(fruit["x"] - center) < frame["radii"][0] / 2


@pytest.mark.parametrize("seed", [6653367501949350508, 3962023812499842731])
def test_web_overfilled_column_ends_by_danger_line(seed):
    # A blocked release used to create a body beyond the upper world limit.
    env = Simulator(WEB_CONFIG)
    env.reset(seed)
    for _ in range(200):
        _, _, ended, truncated, info = env.step(31)
        assert not truncated and not info["error"]
        if ended:
            break
    assert info["termination_reason"] == "danger_line"


def test_web_batch_stays_in_bounds_during_rapid_merges():
    # This sequence used to eject a small fruit when a merged body became
    # dynamic in a compressed pile (seed 346, turn 40).
    batch = BatchSimulator(8, WEB_CONFIG, workers=2, auto_reset=True)
    batch.reset(list(range(340, 348)))
    rng = np.random.default_rng(20261229)
    for _ in range(250):
        _, _, _, _, info = batch.step(rng.integers(0, 64, 8))
        assert not any(row["error"] for row in info)


def test_web_opening_uses_the_seed_after_any_overrides():
    def sequence(seed, overrides=None):
        game = WebSession(WEB_CONFIG, seed, overrides)
        result = [game.state()["current_token"], game.state()["next_token"]]
        for i in range(10):
            game.begin(32, 3.6)
            game.advance(game.env.physics_hz)
            result.append(game.state()["next_token"])
        return result

    normal = sequence(42)
    assert normal[:2] == [0, 0]
    assert max(normal) < 5
    assert normal == sequence(42)
    assert normal[2:] != sequence(43)[2:]
    assert sequence(42, [1, 3, 2]) == [0, 1, 3, 2] + normal[4:]


def test_scripted_large_fruit_does_not_change_other_observation_features():
    game = WebSession(WEB_CONFIG, 42, [7, 3])
    features = game.env.observe()["global"]
    assert features[:10].tolist() == [1.0] + [0.0] * 9
    assert features[-3:].tolist() == pytest.approx([0.5, 1.0, 0.0])
    game.begin(32, 3.6)
    features = game.env.observe()["global"]
    assert features[:10].tolist() == [0.0] * 8 + [1.0, 0.0]


@pytest.mark.parametrize("config_name", ["default.json", "web-desktop.json"])
def test_pointer_drops_replay_at_the_original_positions_and_ticks(tmp_path, config_name):
    config = Path(__file__).resolve().parents[2] / "configs" / config_name
    game = WebSession(config, 42)
    first = game.command({"command": "drop", "action": 21, "position": 2.6})
    assert first["objects"][0]["x"] == pytest.approx(2.6)
    assert first["objects"][0]["y"] == first["drop_height"]
    assert not first["can_drop"]
    interval = 1.0 if config_name == "web-desktop.json" else 0.30
    cooldown_ticks = round(interval * first["physics_hz"])
    game.advance(cooldown_ticks // 2)
    assert game.state()["objects"][0]["vy"] < 0
    game.advance(cooldown_ticks - 1 - cooldown_ticks // 2)
    assert not game.state()["can_drop"]
    second = {"command": "drop", "action": 26, "position": 3.1}
    with pytest.raises(ClientError):
        game.command(second)
    first = game.command({"command": "advance", "ticks": 1})
    assert first["can_drop"] and first["active"]
    if config_name == "web-desktop.json":
        assert first["objects"][0]["vy"] > 0  # First rebound at 1 s.

    dropped = game.command(second)
    assert len(dropped["objects"]) == 2
    assert not dropped["can_drop"]
    final = game.command({"command": "step"})
    assert final["recorded"] == 2
    if config_name == "default.json":
        assert any(abs(obj["angle"]) > 0.05 for obj in final["objects"])
    else:
        assert final["merge_count"] > 0

    replay = game.command({"command": "export"})["text"]
    loaded = game.command({"command": "load", "text": replay})
    assert loaded["replay"]["next_position"] == pytest.approx(2.6)
    for expected in (first, final):
        assert game.state()["can_drop"]
        actual = game.command({"command": "step"})
        assert actual["replay"]["error"] is None
        assert actual["replay"]["index"] == expected["turn"]
        assert actual["total_ticks"] == expected["total_ticks"]
        assert actual["objects"] == expected["objects"]

    path = tmp_path / "pointer.jsonl"
    path.write_text(replay, encoding="utf-8")
    assert verify(path, Simulator(config, debug_events=True)) == 2
    viewer = Viewer(config, 0, path)
    for _ in range(2):
        viewer.begin()
        while viewer.active():
            viewer.tick()
    assert viewer.replay_index == 2
    assert viewer.env.state_hash() == game.env.state_hash()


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
