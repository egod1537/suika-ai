"""Regression checks for a separate AI-study 01 side experiment."""

import numpy as np
import pytest

from planning.spatial.futures import new_world, step
from planning.spatial.next_search import (
    BUDGET,
    landing,
    proposals,
    rank,
    search_next,
    select,
    survivors,
    tail_values,
)
from planning.spatial.safe_audit import paired_delta, safe_actions, summary
from planning.spatial.search import DEFAULT, greedy
from planning.state import same


def trace():
    return dict(
        options=[63, 52, 29],
        raw=[3, 0, 0],
        terminal=[True, False, False],
        e=[0, 0.55, 0.55],
        root=0.35,
        g0=63,
        g1=52,
    )


def test_first_surviving_maximum_and_no_rescue():
    r = trace()
    q = safe_actions(r)
    assert q["g0_safe"] == q["g1_safe"] == 52
    assert q["g0_cost"] == 3 and q["g1_cost"] == 0 and q["live"] == 2
    assert r == trace()
    doomed = r | dict(terminal=[True] * 3, e=[0.0] * 3, g1=63)
    q = safe_actions(doomed)
    assert q["all_terminal"] and q["g0_safe"] == q["g1_safe"] == 63
    assert set(paired_delta(dict(trial=doomed), 8).values()) == {0.0}
    with pytest.raises(ValueError):
        safe_actions(r | dict(g1=29))
    with pytest.raises(ValueError):
        safe_actions(r | dict(e=[1, 0.55, 0.55]))
    with pytest.raises(ValueError):
        safe_actions(r | dict(options=[63, 52, 52]))


def test_nonterminal_denominator_includes_identical_moves():
    r = trace()
    all_dead = r | dict(terminal=[True] * 3, e=[0.0] * 3, g1=63)
    both_live = r | dict(raw=[0, 4, 0], g0=52)
    xs = [
        dict(**safe_actions(t), index=i, episode=i, delta={"score_20": 0.0})
        for i, t in enumerate((all_dead, r, both_live, both_live))
    ]
    report = summary(xs, 100)
    assert report["all_terminal"] == 1 and report["live_possible"] == 3
    assert report["g0"]["avoidable"] == 1 and report["g0"]["share_possible"] == 1 / 3
    assert report["g0"]["share_all"] == 0.25 and report["g1"]["avoidable"] == 0
    assert report["both_live"]["n"] == 2 and report["both_live_disagree"] is None


def test_stable_beam_and_reply_filter():
    assert survivors(
        [9, 8, 8, 8, 6],
        [True, False, False, False, False],
        ["a", "b", "b", "c", "d"],
        2,
    ) == [1, 3]
    assert survivors([9, 11], [True, True], ["a", "a"], 1) == [1]
    trapped = dict(value=30, live_replies=0)
    live = dict(value=1, live_replies=1)
    assert select([trapped, live]) is live
    assert select([trapped]) is trapped
    assert select([live, live.copy()]) is live
    assert rank([48, 96], [False, True], [0.7, 0.8], 0.2, 0.2) == pytest.approx(
        [1.1, 1.96]
    )


def test_landing_and_proposals_use_only_visible_geometry():
    w, p = new_world()
    ob, _ = w.reset(7654)
    for a in (54, 401, 210):
        ob = step(w, a)[0]
    assert len(set(proposals(w, ob, p, 16, 913))) == 16
    x = ob["objects"][::-1].copy()
    x[:, 2:4] = 7.0
    rev = ob | dict(objects=x, object_mask=ob["object_mask"][::-1].copy())
    assert landing(ob, p) == landing(rev, p)
    assert proposals(w, ob, p, 12, 913) == proposals(w, rev, p, 12, 913)
    mask = np.zeros(p.actions, bool)
    mask[[23, 24, 155]] = True
    assert sorted(proposals(w, ob | dict(action_mask=mask), p, 12, 913)) == [
        23,
        24,
        155,
    ]


def test_unseen_previews_are_integrated_out():
    w, p = new_world()
    ob, _ = w.reset(60391)
    ob = step(w, 110)[0]
    g = ob["global"].copy()
    danger = w.frame_state()["danger_line"]
    for depth in (1, 2):
        modified = g.copy()
        for b in range(2 - depth, 2):
            sl = slice(b * p.S, (b + 1) * p.S)
            modified[sl] = np.roll(modified[sl], 1)
        scores = tail_values([ob, ob | {"global": modified}], p, danger, depth, DEFAULT)
        assert scores[0] == pytest.approx(scores[1])
    assert np.array_equal(g, ob["global"])


@pytest.mark.parametrize("enabled", [False, True])
def test_next_does_not_use_hidden_rng_or_advance_live_board(enabled):
    w, p = new_world()
    ob, _ = w.reset(81373)
    ob = step(w, 280)[0]
    before = w.state_hash()
    a, x = search_next(w, p, 721, enabled=enabled)
    assert same(ob, w.observe()) and w.state_hash() == before
    assert x["calls"] == BUDGET == 64 and x["first_candidates"] == 16
    assert x["preview"] == ob["global"][p.S : 2 * p.S].argmax()
    assert x["beam"] == 4 and len({q["action"] for q in x["branches"]}) == 4
    for q in x["branches"]:
        assert q["replies"] == 12 and q["value"] == pytest.approx(
            0.15 * q["first"] + 0.85 * q["cumulative"]
        )
    w.reseed_future(400)
    b, y = search_next(w, p, 721, enabled=enabled)
    assert a == b and x["branches"] == y["branches"] and x["ticks"] == y["ticks"]
    assert ob["action_mask"][a] and select(x["branches"])["action"] == a
    result = greedy(w, p, 721)
    choices = safe_actions(result)
    for key in ("g0", "g1"):
        assert choices[key + "_safe"] == result[key]
