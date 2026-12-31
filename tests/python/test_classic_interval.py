"""Opt-in interval accounting must reproduce the existing live Classic trajectory."""

from pathlib import Path

import numpy as np
import pytest
from merge_sim import BatchSimulator, Simulator, Snapshot

CFG = Path(__file__).resolve().parents[2] / "configs/steam-classic-512.json"


@pytest.fixture(scope="module", autouse=True)
def require_classic():
    try:
        Simulator(CFG)
    except RuntimeError as exc:
        if "MERGE_SIM_PHYSX=ON" in str(exc):
            pytest.skip("Classic not built")
        raise


def test_live_fixed_hold_matches_separate_wait_and_exact_restore():
    fixed, split = Simulator(CFG), Simulator(CFG)
    for seed in [101, 204, 1056]:
        fixed.reset(seed)
        split.reset(seed)
        for i in range(90):
            a = [0, 511, 311, 25, 250, 402, 165][i % 7]
            _, reward, term, trunc, details = fixed.step_classic(a, 16)
            _, r, done, cut, drop = split.step_classic_interval(drop_bin=a)
            merged = list(drop["merge_events"])
            ticks = drop["physics_ticks"]
            if not done and not cut:
                before = split.observe()["global"][:10].copy()
                _, extra, done, cut, wait = split.step_classic_interval(wait_ticks=16)
                r += extra
                assert wait["turn"] == drop["turn"]
                assert wait["physics_ticks"] <= 16
                assert all(
                    m["tick"] > drop["total_physics_ticks"]
                    for m in wait["merge_events"]
                )
                np.testing.assert_array_equal(split.observe()["global"][:10], before)
                ticks += wait["physics_ticks"]
                merged.extend(wait["merge_events"])
            assert (done, cut, r, ticks) == (
                term,
                trunc,
                reward,
                details["physics_ticks"],
            )
            assert [
                {k: v for k, v in m.items() if k not in ("x", "y")} for m in merged
            ] == details["merge_events"]
            assert fixed.state_hash() == split.state_hash()
            if term or trunc:
                break
        restored = Simulator(CFG)
        restored.restore(Snapshot.from_bytes(split.snapshot().to_bytes()))
        assert restored.state_hash() == fixed.state_hash()


def test_interval_validation_and_batch_atomicity():
    batch = BatchSimulator(2, str(CFG), workers=2)
    batch.reset([15, 17])
    before = batch.state_hashes()
    with pytest.raises(RuntimeError):
        batch.step_classic_interval([(30, None), (None, 3)])
    assert batch.state_hashes() == before
    batch.step_classic_interval([(511, None), (0, None)])
    before = batch.state_hashes()
    for choice in [(None, 0), (None, 51), (512, None), (0, 1), (None, None)]:
        with pytest.raises((ValueError, IndexError)):
            batch.step_classic_interval([(None, 3), choice])
        assert batch.state_hashes() == before
    r = batch.step_classic_interval([(None, 3), (None, 50)])
    assert [x["physics_ticks"] for x in r[-1]] == [3, 50]
    r = batch.step_classic_interval([(None, 13), (125, None)])
    assert [x["turn"] for x in r[-1]] == [1, 2]


def test_wait_reward_and_terminal_boundaries_at_real_ticks():
    found_reward = found_over = False
    for seed in range(16):
        env = Simulator(CFG)
        env.reset(seed)
        previous = 0
        for i in range(200):
            _, r, term, trunc, d = env.step_classic_interval(
                drop_bin=254 if seed < 8 else (31 * i) % 512
            )
            assert r == d["score"] - previous
            previous = d["score"]
            if term or trunc:
                break
            _, r, term, trunc, w = env.step_classic_interval(wait_ticks=50)
            assert (
                w["physics_ticks"]
                == w["total_physics_ticks"] - d["total_physics_ticks"]
            )
            assert (
                r
                == w["score"] - previous
                == sum(x["points"] for x in w["merge_events"])
            )
            found_reward |= r > 0
            previous = w["score"]
            if term or trunc:
                found_over |= term
                with pytest.raises(RuntimeError):
                    env.step_classic_interval(wait_ticks=3)
                break
        if found_reward and found_over:
            break
    assert found_reward and found_over


def test_search_reseed_never_changes_visible_pair_or_live_environment():
    env = Simulator(CFG)
    env.reset(71)
    env.begin_desktop_decision_at_position(0, env.action_position(0))
    with pytest.raises(RuntimeError):
        env.reseed_future(601)
    while not env.can_drop():
        env.tick()
    source = env.state_hash()
    before = env.observe()
    clone = env.clone()
    clone.reseed_future(6001)
    for name, array in before.items():
        np.testing.assert_array_equal(array, clone.observe()[name])
    assert clone.clone().state_hash() == clone.state_hash()
    clone.step_classic(225, 16)
    assert env.state_hash() == source


def test_atomic_curriculum_restore_and_first_reward():
    live = Simulator(CFG)
    live.reset(41)
    for a in [300, 401, 2, 410, 382, 0, 55, 19, 135]:
        *_, info = live.step_classic_interval(drop_bin=a, hold_ticks=16)
    assert info["score"] >= 0
    snap = Snapshot.from_bytes(live.snapshot().to_bytes())
    batch = BatchSimulator(3, str(CFG), workers=2, auto_reset=True)
    batch.reset([987, 988, 989])
    hashes = batch.state_hashes()
    invalid = Simulator()
    invalid.reset(4303)
    with pytest.raises((ValueError, RuntimeError)):
        batch.restore_at([0, 2], [snap, invalid.snapshot()])
    with pytest.raises(ValueError):
        batch.restore_at([0, 0], [snap, snap])
    assert batch.state_hashes() == hashes
    obs, restored = batch.restore_at([0, 2], [snap, snap])
    assert batch.state_hashes() == [live.state_hash(), hashes[1], live.state_hash()]
    assert restored[0]["score"] == info["score"]
    np.testing.assert_array_equal(obs["objects"][0], live.observe()["objects"])
    _, r, *_, actual = live.step_classic_interval(drop_bin=99, hold_ticks=16)
    _, rewards, *_ = batch.step_classic_interval(
        [(99, None), (511, None), (99, None)], hold_ticks=16
    )
    assert rewards[0] == rewards[2] == r == actual["score"] - info["score"]
    assert batch.state_hashes()[0] == batch.state_hashes()[2] == live.state_hash()


def test_motion_labels_align_with_current_visible_pose_and_leave_hash_unchanged():
    env = Simulator(CFG)
    env.reset(2006)
    batch = BatchSimulator(1, str(CFG))
    batch.reset([2006])
    for action in (11, 122, 302, 310, 309, 99):
        env.step_classic(action, 16)
        batch.step_classic([action], 16)
        h = env.state_hash()
        labels = env.training_motion()
        frame = env.frame_state()
        assert h == env.state_hash() == batch.state_hashes()[0]
        assert labels == batch.training_motion()[0]
        assert len(labels) == env.observe()["object_mask"].sum()
        for (i, theta, omega, birth), obj in zip(labels, frame["objects"], strict=True):
            assert i == obj["id"] and theta == obj["angle"] and np.isfinite(omega)
            assert birth <= frame["total_ticks"]


def test_motion_interval_labels_use_two_ticks_without_changing_actions():
    ref, instrumented = Simulator(CFG), Simulator(CFG)
    ref.reset(7101)
    instrumented.reset(7101)
    with pytest.raises(ValueError):
        instrumented.step_classic_interval(
            drop_bin=40, hold_ticks=1, training_labels=True
        )
    observed = 0
    for i in range(50):
        a = (109 * i) % 512
        *_, info = instrumented.step_classic_interval(
            drop_bin=a, hold_ticks=16, training_labels=True
        )
        ref.step_classic(a, 14)
        prior = {
            o["id"]: (o["vx"], o["vy"], w)
            for o, (_, _, w, _) in zip(
                ref.frame_state()["objects"], ref.training_motion(), strict=True
            )
        }
        if not ref.is_finished():
            ref.tick()
        if not ref.is_finished():
            ref.tick()
        assert ref.state_hash() == instrumented.state_hash()
        rows = info.get("training_motion", [])
        assert "training_motion" not in ref.last_result()[-1]
        for o, (j, a0, w, _), row in zip(
            ref.frame_state()["objects"], ref.training_motion(), rows, strict=True
        ):
            assert len(row) == 7
            if row[-1]:
                observed += 1
                x, y, z = prior[j]
                np.testing.assert_allclose(
                    row[:6],
                    [
                        np.sin(a0),
                        np.cos(a0),
                        w,
                        (o["vx"] - x) * 25,
                        (o["vy"] - y) * 25,
                        (w - z) * 25,
                    ],
                    atol=1e-4,
                    rtol=1.0e-5,
                )
            else:
                assert row == [0.0] * 7
        if ref.is_finished():
            break
    assert observed > 20
