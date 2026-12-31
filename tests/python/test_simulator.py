import json
import random

import numpy as np
import pytest

from merge_sim import BatchSimulator, Simulator, Snapshot, build_info
from merge_sim.replay import record, verify
from merge_sim.viewer import Viewer


def check_obs(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        np.testing.assert_array_equal(value, expected[key], err_msg=key)


def check_result(actual, expected):
    check_obs(actual[0], expected[0])
    assert actual[1:] == expected[1:]


def config_path(tmp_path, **changes):
    from merge_sim import _default_config

    config = json.loads(_default_config.read_text(encoding="utf-8"))
    config.update(changes)
    path = tmp_path / "test.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_frame_counters_match_policy_results_without_changing_render_state():
    env = Simulator(debug_events=True)
    env.reset(42)
    for action in (0, 31, 63, 31):
        env.begin_decision(action)
        env.tick()
        for _ in range(2):
            _, reward, _, _, info = env.last_result()
            render = env.render_state()
            assert "reward" not in render
            assert env.frame_state() == {
                **render, "reward": reward, "physics_ticks": info["physics_ticks"],
                "total_ticks": info["total_physics_ticks"], "merge_count": info["merge_count"],
                "decision_timeout": info["decision_timeout"],
            }
            while env.decision_active():
                env.tick()


def test_observation_api(tmp_path):
    assert build_info()["engine"] == "3.2.0"
    path = config_path(tmp_path, action_bins=17, max_observed_objects=19,
                       tokens=[{"radius": 0.3}, {"radius": 0.5}], spawn_distribution=[1])
    env = Simulator(path)
    obs, info = env.reset(seed=42)
    schema = env.schema()
    assert schema == dict(max_objects=19, object_features=6, global_features=5,
                          actions=17, token_types=2, spawnable_types=1)
    assert obs["objects"].shape == (19, 6)
    assert obs["objects"].dtype == np.float32
    assert obs["global"].dtype == np.float32
    assert obs["object_mask"].dtype == obs["action_mask"].dtype == np.bool_
    assert obs["objects"].flags.c_contiguous and obs["action_mask"].flags.c_contiguous
    assert obs["object_mask"].sum() == 0 and obs["action_mask"].sum() == 17
    np.testing.assert_array_equal(obs["global"], [1, 1, 0.5, 1, 0])
    assert info["physics_ticks"] == 0 and info["termination_reason"] is None
    assert set(obs) == {"objects", "object_mask", "global", "danger_timer", "action_mask"}
    env.begin_decision(8)
    assert not env.legal_actions().any()
    assert env.tick()
    moving = env.observe()
    assert moving["objects"][0, 3] < 0
    assert moving["global"][-1] > 0
    with pytest.raises(RuntimeError):
        env.step(3)
    while env.decision_active():
        env.tick()
    assert env.last_result()[-1]["physics_ticks"] >= 36
    check_obs(obs, Simulator(path).reset(42)[0])
    moving["objects"].fill(0)
    assert env.observe()["objects"].any()
    with pytest.raises(IndexError):
        env.step(-1)


@pytest.mark.parametrize("seed", range(100))
def test_determinism(seed):
    first, second = Simulator(), Simulator()
    rng = random.Random(2026 + seed)
    check_obs(first.reset(seed)[0], second.reset(seed)[0])
    for _ in range(16):
        action = rng.randrange(64)
        actual = first.step(action)
        check_result(actual, second.step(action))
        assert first.state_hash() == second.state_hash()
        assert not actual[-1]["error"]
        if first.is_finished():
            break


@pytest.mark.parametrize("seed", range(104))
def test_snapshot_branches(seed):
    env = Simulator(debug_events=True)
    env.reset(seed)
    rng = random.Random(4286 + seed)
    # Some paths reuse one drop position to exercise repeated and chain merges.
    for _ in range(seed % 14 + 2 + 20 * (seed % 4 == 0)):
        env.step(32 if seed % 3 == 0 else rng.randrange(64))
        if env.is_finished():
            env.reset(seed)
    exact = env.snapshot()
    fast = env.snapshot(mode="fast")
    assert exact.mode == "exact" and fast.mode == "fast"
    serialized = Snapshot.from_bytes(fast.to_bytes())
    assert serialized.mode == "exact"
    root = env.state_hash()
    for branch_index in range(2):
        env.restore(exact)
        expected = []
        actions = [rng.randrange(64) for _ in range(5)]
        if branch_index == 1:
            env.reseed_future(seed + 1000)
        for action in actions:
            result = env.step(action)
            expected.append((result, env.state_hash(), env.render_state()))
            if env.is_finished():
                break
        for snapshot in (serialized, fast):
            env.restore(snapshot)
            assert env.state_hash() == root
            if branch_index == 1:
                env.reseed_future(seed + 1000)
            branch = env.clone("fast" if snapshot.mode == "fast" else "exact")
            for action, (result, state_hash, render) in zip(actions, expected):
                check_result(branch.step(action), result)
                assert branch.state_hash() == state_hash
                assert branch.render_state() == render
            assert branch.state_hash() != env.state_hash()
        env.restore(exact)
    assert env.state_hash() == root


def test_snapshot_compatibility_and_transaction(tmp_path):
    env = Simulator()
    env.reset(11)
    snapshot = env.snapshot()
    env.step(1)
    before = env.state_hash()
    content = json.loads(snapshot.to_bytes())
    content["state_hash"] = "corrupted"
    with pytest.raises(RuntimeError, match="state hash mismatch"):
        env.restore(Snapshot.from_bytes(json.dumps(content).encode()))
    assert env.state_hash() == before
    with pytest.raises(ValueError, match="configuration"):
        Simulator(config_path(tmp_path, action_bins=2)).restore(snapshot)
    content["snapshot_version"] += 1
    with pytest.raises(ValueError, match="version"):
        Snapshot.from_bytes(json.dumps(content).encode())


def test_merge_placement_limits_deep_overlap(tmp_path):
    def run(search_radius):
        path = config_path(tmp_path, gravity=[0, 0], tokens=[{"radius": 0.18}, {"radius": 0.28}, {"radius": 0.72}],
                           spawn_distribution=[0.5, 0.5], action_bins=101, minimum_drop_interval=0,
                           max_decision_duration=1 / 120, merge_search_radius=search_radius)
        env = Simulator(path, debug_events=True)
        env.reset(13)
        env.step(50)
        env.step(42)
        info = env.step(51)[-1]
        assert info["merge_count"] == 1 and info["merge_events"][0]["result_type"] == 2
        first, second = env.render_state()["objects"]
        distance = np.hypot(first["x"] - second["x"], first["y"] - second["y"])
        return 1 - distance / (0.18 + 0.72), info

    raw, _ = run(0)
    corrected, info = run(1)
    assert raw > 0.25
    assert corrected <= 0.15
    assert info["merge_events"][0]["position_corrected"]


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
def test_parallel_batch_matches_singles(workers):
    size = 8
    seeds = list(range(size))
    batch = BatchSimulator(size, workers=workers)
    singles = [Simulator() for _ in seeds]
    obs, info = batch.reset(seeds)
    assert obs["objects"].shape == (8, 128, 15)
    assert obs["action_mask"].shape == (8, 64)
    assert obs["object_mask"].shape == (8, 128)
    assert obs["global"].shape == (8, 13)
    assert obs["danger_timer"].shape == (8,)
    for i, single in enumerate(singles):
        expected_obs, expected_info = single.reset(seeds[i])
        check_obs({key: value[i] for key, value in obs.items()}, expected_obs)
        assert info[i] == expected_info
    assert len(set(batch.state_hashes())) == size
    rng = random.Random(9)
    for _ in range(30):
        actions = [rng.randrange(64) for _ in seeds]
        out, rewards, terminated, truncated, rows = batch.step(np.array(actions, dtype=np.int64))
        assert rewards.dtype == np.int64 and terminated.dtype == truncated.dtype == np.bool_
        for i, env in enumerate(singles):
            check_result(({k: v[i] for k, v in out.items()}, rewards[i], terminated[i], truncated[i], rows[i]),
                         env.step(actions[i]))
        assert batch.state_hashes() == [single.state_hash() for single in singles]
        reset = [i for i, single in enumerate(singles) if single.is_finished()]
        if reset:
            new_seeds = [rng.randrange(10000) for _ in reset]
            batch.reset_at(reset, new_seeds)
            for i, seed in zip(reset, new_seeds):
                singles[i].reset(seed)
    before = batch.state_hashes()
    obs, _ = batch.reset_at([3, 1], [100, 101])
    assert obs["objects"].shape == (2, 128, 15)
    after = batch.state_hashes()
    assert all(before[i] == after[i] for i in [0, 2, 4, 5, 6, 7])
    assert after[3] == simulator_hash(100) and after[1] == simulator_hash(101)
    with pytest.raises(IndexError):
        batch.step([5] * 7 + [65])
    with pytest.raises(ValueError, match="duplicate"):
        batch.reset_at([0, 0], [1, 2])
    assert batch.state_hashes() == after
    obs, info = batch.reset_at([], [])
    assert obs["objects"].shape == (0, 128, 15) and info == []


def simulator_hash(seed):
    env = Simulator()
    env.reset(seed)
    return env.state_hash()


def test_batch_auto_reset(tmp_path):
    path = config_path(tmp_path, max_episode_turns=1)
    batch = BatchSimulator(2, path, workers=2, auto_reset=True)
    batch.reset([11, 22])
    obs, _, terminated, truncated, info = batch.step([32, 12])
    assert truncated.all() and not terminated.any()
    assert not obs["object_mask"].any() and obs["action_mask"].all()
    assert info[0]["final_observation"]["object_mask"].any()
    assert not info[0]["final_observation"]["action_mask"].any()
    assert info[0]["reset_seed"] != info[1]["reset_seed"]
    fixed = BatchSimulator(2, path, workers=2)
    fixed.step([32, 12])
    with pytest.raises(RuntimeError, match="finished"):
        fixed.step([32, 12])


def test_replay_and_rgb(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    env = Simulator()
    path = tmp_path / "sample.jsonl"
    assert record(path, env, 42, [32, 33, 15, 9, 6, 10, 7, 54]) == 8
    restored = Simulator()
    assert verify(path, restored) == 8
    assert env.state_hash() == restored.state_hash()
    frame = restored.render_rgb(288, 400)
    assert frame.shape == (400, 288, 3) and frame.dtype == np.uint8
    assert not pygame.display.get_init()
    assert env.state_hash() == restored.state_hash()
    viewer = Viewer(None, 1, path)
    viewer.handle(pygame, pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PERIOD))
    assert viewer.env.decision_active()
    assert viewer.env.last_result()[-1]["physics_ticks"] == 1
    viewer.handle(pygame, pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
    assert viewer.replay_index == 1
    for _ in range(7):
        viewer.handle(pygame, pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
    assert viewer.env.state_hash() == restored.state_hash()
    assert viewer.replay_index == 8
    surface = pygame.Surface((660, 500))
    viewer.draw(pygame, surface, pygame.font.Font(None, 22))
    assert pygame.surfarray.array3d(surface).max() > 120
    content = path.read_text().splitlines()
    row = json.loads(content[-1])
    row["ticks"] += 1
    content[-1] = json.dumps(row)
    path.write_text("\n".join(content), encoding="utf-8")
    with pytest.raises(ValueError, match="turn 8"):
        verify(path, restored)
