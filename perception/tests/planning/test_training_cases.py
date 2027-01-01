"""Checks of mechanics and data separation, not generalization tests."""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

from planning.spatial.boundary import contact_intervals, midpoint, refine
from planning.spatial.futures import new_world, step
from planning.spatial.motion import check_wait, extra, motion_changes
from planning.spatial.motion_key import keys, landing_key, objects
from planning.spatial.next_search import landing
from planning.spatial.robustness import local, move, neighbourhood
from planning.spatial.selected import case, contrast, outcome, replay, root
from planning.state import public_board, same


def test_replay_and_selected_counterfactual_labels_only():
    if sys.platform == "darwin" and platform.machine() == "arm64":
        # This build reaches the danger line before the labeled Windows branch.
        # Fail closed instead of exporting labels on a different board.
        from planning.spatial.stage_replay import replay as replay_game

        env, p, src = case()
        with pytest.raises(ValueError, match="illegal replay action"):
            replay_game(env, p, src, hold=28)
        assert env.is_terminated()
        assert (
            env.frame_state()["turn"],
            env.score,
            env.frame_state()["total_ticks"],
        ) == (149, 1040, 9202)
        return
    if sys.platform != "win32":
        pytest.skip("the selected counterfactual is a Windows Classic trajectory")
    w, p, src = root()
    assert src["usage"] == "selected-training-only"
    snap = w.snapshot("exact")
    board = public_board(w.observe(), p)
    path = replay(w, p, src)
    assert (path["score"], path["turns"], path["clear"]) == (6595, 608, [372])
    assert path["milestones"]["384"]["score"] == 4139
    rows = []
    for a, t in ((19, 28), (20, 28), (21, 28), (20, 16), (20, 40)):
        w.restore(snap)
        rows.append(outcome(w, p, src, a, t))
    assert [q["score"] for q in rows] == [3770, 4042, 3754, 3754, 3770]
    assert [q["clear"] for q in rows] == [None, 372, None, None, None]
    assert rows[1]["survival_after"] == {"2": True, "10": True}
    pairs = contrast(board, rows)
    pair = next(q for q in pairs if q["inputs"]["options"] == [(19, 28), (20, 28)])
    assert set(pair["inputs"]) == {"board", "options"}
    assert set(pair["inputs"]["board"]).isdisjoint(
        {"seed", "episode_seed", "prefix", "future", "outcome", "label"}
    )
    assert (
        pair["labels"]["first_delta"] == -10 and pair["labels"]["horizon_delta"] == 272
    )
    assert pair["labels"]["positive"] == 1
    assert {q["labels"]["axis"] for q in pairs} == {"position", "timing"}


def test_position_only_collision_and_velocity_disambiguation():
    _, p, _ = case()
    fixture = Path(__file__).resolve().parents[3] / "docs/research/v01/alias.json"
    states = json.loads(fixture.read_bytes())["states"]
    assert [v["offset"] for v in states] == [-8, -7]
    if sys.platform == "win32":
        w, p, _ = root()
        snap = w.snapshot("exact")
        for v in states:
            w.restore(snap)
            a, x = local(w, v["offset"])
            move(w, a, x, 16)
            ob = w.observe()
            assert landing(ob, p) == landing_key(ob, p, 7.979, "position")
            np.testing.assert_array_equal(objects(ob, p), v["objects"])
    for mode in ("position", "projected", "selective"):
        a, b = (keys(q["objects"], p, 7.979, mode) for q in states)
        assert (a == b) == (mode == "position")
    rows = [(1, 1.2, 3.5, 0.1, 0.2), (2, 2.2, 5.5, 0.2, -0.1)]
    assert keys(rows, p, 7.979, "projected") == keys(rows[::-1], p, 7.979, "projected")


def test_robustness_uses_complete_neighbourhood():
    rows = [
        dict(
            offset=i,
            x=float(i),
            delay=t,
            success=i == 1 or t == 1,
            survived_384=True,
            score=1,
        )
        for i in range(3)
        for t in range(3)
    ]
    [center] = neighbourhood(rows)
    assert center["offset"] == center["delay"] == 1 and center["clears"] == 5
    assert not neighbourhood(rows[:-1])
    with pytest.raises(ValueError):
        neighbourhood(rows + [rows[0]])


@pytest.mark.parametrize("contact", [False, True])
def test_boundary_and_budget_on_hidden_future_change(contact):
    w, p = new_world()
    w.reset(86222)
    ob, *_ = step(w, 12)
    pre = w.state_hash()
    action, a = refine(w, p, 123, contact=contact)
    assert w.state_hash() == pre and same(ob, w.observe())
    assert a["calls"] == a["first_calls"] + a["second_calls"] == 64
    assert a["local_calls"] == 8
    w.reseed_future(2177)
    other, b = refine(w, p, 123, contact=contact)
    assert action == other and a["probes"] == b["probes"]
    x = dict(terminal=False, first=1, chain=(2, 3), touch=(2, 11))
    probes = {
        18: x,
        22: x | dict(chain=(2,)),
        31: x | dict(first=60, chain=(2,), touch=(1, 1)),
    }
    assert midpoint(probes, np.ones(64, bool), 3) == 20
    assert midpoint({18: x, 19: x}, np.ones(64, bool), 3) is None
    fixtures = {
        2: x | dict(first_raw=16),
        6: x | dict(first_raw=16, touch=(5, 1)),
        10: x | dict(first_raw=16, terminal=True),
    }
    assert contact_intervals(fixtures, np.ones(16, bool)) == [4]


def test_speed_decision_and_event_accounting():
    assert extra("fixed40", 16, 0.1) == 24
    assert extra("speed40", 16, 0.49) == 0
    assert extra("speed28", 16, 0.5) == 12
    assert extra("speed40", 16, 0.5) == 24
    assert extra("cascade", 16, 0.5) == 12
    assert extra("cascade", 28, 0.5) == 12
    assert extra("cascade", 40, 1) == 0
    assert extra("cascade", 28, 0.1) == 0
    samples = {t: (0, 0.5, {1: (1.0, 0.5)}) for t in (16, 28, 40)}
    samples[55] = (1, 0.4, {2: (1.0, 0.5)})
    result = motion_changes(samples)
    assert result["fast_change_16"] == result["gain_16"] == 1


def test_terminal_missing_global_is_not_a_consumed_fruit():
    initial = {"global": np.array([1, 0, 0, 1])}

    def output(vals, done=False, turn=8):
        return ({"global": np.array(vals)}, 0, done, False, {"turn": turn})

    check_wait(initial, output([0, 0, 0, 1], True), 8, 2)
    check_wait(initial, output([1, 0, 0, 1]), 8, 2)
    for bad in (
        output([0, 0, 0, 1]),
        output([0, 1, 0, 1], True),
        output([0, 0, 0, 1], True, turn=9),
    ):
        with pytest.raises(ValueError):
            check_wait(initial, bad, 8, 2)
