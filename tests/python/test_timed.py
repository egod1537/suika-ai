"""Independent Box2D timing protocol, including rewind and vector dispatch."""

import json
from pathlib import Path

import numpy as np
import pytest
from merge_sim import BatchSimulator, Simulator, Snapshot

BASE = Path(__file__).resolve().parents[2] / "configs" / "default.json"


def config(tmp_path, **changes):
    p = tmp_path / "timed.json"
    p.write_text(json.dumps({**json.loads(BASE.read_text()), **changes}))
    return p


def test_timed_contract_preserves_queue_and_validates_before_mutation():
    env = Simulator(BASE)
    env.reset(19)
    assert not env.can_wait()
    with pytest.raises(RuntimeError):
        env.step_timed(wait_ticks=6)
    drop = env.step_timed(drop_bin=12)
    assert drop[-1]["physics_ticks"] == 36
    assert env.can_wait() and env.can_drop()
    origin = env.state_hash()
    for args, err in [
        ({}, ValueError),
        (dict(drop_bin=2, wait_ticks=12), ValueError),
        (dict(drop_bin=-1), IndexError),
        (dict(drop_bin=64), IndexError),
        (dict(wait_ticks=-1), IndexError),
        (dict(wait_ticks=0), ValueError),
        (dict(wait_ticks=121), ValueError),
    ]:
        with pytest.raises(err):
            env.step_timed(**args)
        assert env.state_hash() == origin
    no_wait = env.clone()
    a, reward, terminated, truncated, info = env.step_timed(wait_ticks=6)
    assert not (reward or terminated or truncated)
    assert info["turn"] == 1 and info["total_physics_ticks"] == 42
    assert info["physics_ticks"] == 6 and a["objects"][0, 1] < drop[0]["objects"][0, 1]
    np.testing.assert_array_equal(a["global"], drop[0]["global"])
    assert env.can_wait()
    assert env.step_timed(wait_ticks=120)[-1]["physics_ticks"] == 120
    assert not env.can_wait()
    with pytest.raises(RuntimeError):
        env.step_timed(wait_ticks=6)
    a = env.step_timed(drop_bin=48)
    b = no_wait.step_timed(drop_bin=48)
    np.testing.assert_array_equal(a[0]["global"], b[0]["global"])
    assert env.can_wait() and a[-1]["turn"] == 2
    env.step(4)
    assert not env.can_wait()
    env.reset(19)
    assert not env.can_wait()


def test_wait_awards_merges_and_exact_and_fast_restore_mid_interval(tmp_path):
    env = Simulator(config(tmp_path, spawn_distribution=[1]), debug_events=True)
    env.reset(101)
    env.step_timed(drop_bin=32)
    env.step_timed(wait_ticks=120)
    env.step_timed(wait_ticks=120)
    env.step_timed(drop_bin=32)
    env.step_timed(wait_ticks=30)
    assert env.score == 0
    env.begin_timed(wait_ticks=120)
    for _ in range(7):
        env.tick()
    assert env.decision_active() and not env.can_wait() and not env.can_drop()
    origin = env.state_hash()
    with pytest.raises(RuntimeError):
        env.begin_timed(drop_bin=0)
    encoded = env.snapshot().to_bytes()
    payload = json.loads(encoded)
    assert payload["snapshot_version"] == 2
    with pytest.raises(ValueError):
        Snapshot.from_bytes(json.dumps({**payload, "snapshot_version": 1}).encode())
    restored = env.clone("fast")
    restored.restore(Snapshot.from_bytes(encoded))
    branches = [env, env.clone("fast"), env.clone("exact"), restored]
    for branch in branches:
        assert branch.state_hash() == origin
        while branch.decision_active():
            branch.tick()
        _, reward, _, _, info = branch.last_result()
        assert info["merge_count"] == 1 and reward == info["score"] > 0
        assert info["turn"] == 2 and info["physics_ticks"] == 120
        assert branch.state_hash() == env.state_hash()
        assert branch.last_result()[1:] == env.last_result()[1:]
    env.reset(101)
    env.step(32)
    assert json.loads(env.snapshot().to_bytes())["snapshot_version"] == 1


def test_wait_cannot_defeat_the_episode_limit(tmp_path):
    env = Simulator(config(tmp_path, max_episode_turns=3))
    env.reset(31)
    for action in (3, 32, 60):
        if env.can_wait():
            for _ in range(2):
                env.step_timed(wait_ticks=120)
        result = env.step_timed(drop_bin=action)
    assert result[3] and not result[2]
    assert (
        result[-1]["turn"] == 3
        and result[-1]["total_physics_ticks"] == 3 * 36 + 4 * 120
    )
    assert env.is_finished() and not env.can_wait() and not env.can_drop()
    for args in (dict(drop_bin=1), dict(wait_ticks=12)):
        with pytest.raises(RuntimeError):
            env.step_timed(**args)


def test_mixed_batch_atomicity_and_auto_reset(tmp_path):
    path = config(tmp_path, max_episode_turns=2)
    batch = BatchSimulator(2, path, workers=2, auto_reset=True)
    batch.reset([11, 12])
    scalar = [Simulator(path), Simulator(path)]
    for i, env in enumerate(scalar):
        env.reset(11 + i)
    origin = batch.state_hashes()
    for actions, error in [
        ([(4, None), (None, 12)], RuntimeError),
        ([(None, None), (0, None)], ValueError),
        ([(4, None), (2, 12)], ValueError),
        ([(1, None)], ValueError),
    ]:
        with pytest.raises(error):
            batch.step_timed(actions)
        assert origin == batch.state_hashes()
    for actions in [
        [(0, None), (2, None)],
        [(None, 6), (3, None)],
        [(63, None), (42, None)],
    ]:
        rows, rewards, term, trunc, infos = batch.step_timed(actions)
        for i, (drop, wait) in enumerate(actions):
            obs, reward, t, u, info = scalar[i].step_timed(
                drop_bin=drop, wait_ticks=wait
            )
            assert (rewards[i], term[i], trunc[i]) == (reward, t, u)
            assert infos[i]["total_physics_ticks"] == info["total_physics_ticks"]
            if t or u:
                for key, value in obs.items():
                    np.testing.assert_array_equal(
                        infos[i]["final_observation"][key], value
                    )
                obs, _ = scalar[i].reset(infos[i]["reset_seed"])
            for key, value in obs.items():
                np.testing.assert_array_equal(rows[key][i], value)
        assert batch.state_hashes() == [e.state_hash() for e in scalar]
