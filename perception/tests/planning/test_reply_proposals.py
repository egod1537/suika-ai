"""Smoke tests for the post hoc NEXT proposal comparison."""

from itertools import repeat

import numpy as np
import pytest

from planning.spatial.diagnostics import geometry
from planning.spatial.reply_proposals import segments, status, variants


def test_reply_budget_all_anchors_and_other_kinds():
    grid = np.arange(512)
    xs = np.linspace(0.444, 5.604, 512)
    for pieces in ([], [(1.2, 2, 1), (2.2, 2.0, 2), (4.9, 3, 0), (2.71, 4.1, 1)]):
        arms = variants(grid, xs, 1, pieces, geometry()["radii"])
        assert set(arms) == {"orig", "even", "interval", "gaps"}
        assert all(len(v) == len(set(v)) == 12 for v in arms.values())
        assert arms["orig"][:6] == arms["interval"][:6] == arms["gaps"][:6]
        assert len(set(arms["orig"]) - set(arms["interval"])) <= 4
        assert arms == variants(
            grid, xs, 1, list(reversed(pieces)), geometry()["radii"]
        )
    with pytest.raises(ValueError, match="full"):
        variants(grid[:-1], xs, 1, pieces, geometry()["radii"])


def test_missing_a_reply_is_not_an_exhaustive_negative():
    dead = dict(terminal=True, cut=False, raw=20)
    grid = range(512)
    entries = dict(zip(grid, repeat(dead, 512), strict=True))
    assert (
        status({i: entries[i] for i in range(12)}, grid)["outcome"] == "no_live_sample"
    )
    assert status(entries, grid)["outcome"] == "all_legal_terminal"
    for i in [30, 31, 33, 34]:
        entries[i] = dict(terminal=False, cut=False, raw=0 if i <= 33 else 10)
    assert status(entries, grid) == dict(tried=512, live=4, best=10, outcome="live")
    assert segments(entries) == [
        dict(start=30, through=31, gain=0),
        dict(start=33, through=33, gain=0),
        dict(start=34, through=34, gain=10),
    ]
    entries[42] = dict(dead, cut=True)
    with pytest.raises(ValueError, match="censored"):
        status(entries, grid)
    with pytest.raises(ValueError, match="incomplete"):
        segments({i: entries[i] for i in range(12)})
    with pytest.raises(ValueError, match="invalid"):
        status({512: dead}, grid)


def test_child_sets_independent_of_hidden_preview():
    pytest.importorskip("merge_sim")
    from planning.spatial.futures import new_world, step
    from planning.spatial.reply_proposals import reply_sets

    env, p = new_world()
    env.reset(4321)
    child, _, _, _, _ = step(env, 105)
    root = env.state_hash()
    a = reply_sets(env, child, p, 44)
    child["global"][p.S : 2 * p.S] = 0
    assert reply_sets(env, child, p, 44) == a
    assert root == env.state_hash()


def test_recomputed_beam_keeps_stable_ties_and_uses_live_first():
    from planning.spatial.reply_bench import choose, optimize

    def item(i, score, terminal=False):
        a = dict(action=i, first_raw=2, first=0.25, terminal=False)
        a["replies"] = [
            dict(action=k, terminal=terminal, raw=k, value=score) for k in range(12)
        ]
        return a

    feats = [item(5, 0.3), item(6, 0.3), item(7, 0.4, True), item(8, 0.1)]
    cached = {a["action"]: a for a in feats}
    assert optimize(feats, cached, 5)["second"] == 0
    assert optimize(feats, cached, 5)["action"] == 5
    with pytest.raises(ValueError, match="winner"):
        optimize(feats, cached, 6)
    changed = item(7, 0.4, True)
    changed["replies"][4]["terminal"] = False
    new = optimize(feats, {**cached, 7: changed}, 5)
    assert (new["action"], new["second"], new["live_replies"]) == (7, 4, 1)
    assert (new["calls"], new["gain"]) == (64, 6)
    with pytest.raises(ValueError, match="budget"):
        choose(feats[0], feats[0]["replies"][:-1])
    with pytest.raises(ValueError, match="repeated"):
        optimize(2 * feats, cached, 5)
    with pytest.raises(ValueError, match="exceeded"):
        optimize(feats + [item(9, 0.1)], {**cached, 9: item(9, 0.1)}, 5)


def test_terminal_beam_does_not_invent_a_public_reply():
    from planning.spatial.reply_bench import optimize

    roots = [dict(action=i, terminal=True, replies=[]) for i in range(16)]
    assert optimize(roots, {}, 4) == dict(
        action=4, second=None, live_replies=0, calls=16
    )
    roots[5]["terminal"] = False
    with pytest.raises(ValueError, match="empty beam"):
        optimize(roots, {}, 4)
