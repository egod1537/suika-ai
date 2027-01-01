"""One inward wall probe. No test game or discovery sibling can enter the sample."""

import numpy as np
import pytest

from planning.spatial.wall_audit import (
    ANCHORS,
    OFFSET,
    best,
    compare,
    option,
    partition,
    summary,
)

GRID = np.linspace(0.5, 5.7, 512)
RADII = (0.23, 0.30, 0.42, 0.48, 0.60, 0.79, 0.90)
ORIG = [*ANCHORS, 317, 258, 377, 51, 153, 460]


def test_episode_siblings_and_all_test_boards_excluded():
    bank = [
        dict(index=i, split=s, episode_seed=e)
        for i, (s, e) in enumerate(
            [("train", 23), ("test", 25), ("train", 23), ("val", 26)]
        )
    ]
    assert partition(bank, [0]) == ([bank[3]], {23})
    with pytest.raises(ValueError, match="discovery"):
        partition(bank, [1])


def test_near_level_large_pair_keeps_anchors_and_one_budget_slot():
    disk = [(2.68, 3.11, 6), (4.59, 3.38, 6)]
    for flip in (False, True):
        objects = [(6.2 - x if flip else x, y, k) for x, y, k in disk]
        q = option(GRID, 4, objects, RADII, ORIG)
        assert q["end"] == (0 if flip else 511)
        assert q["reason"] == "swap" and q["removed"] not in ANCHORS
        assert q["proposed"] == (OFFSET if flip else 511 - OFFSET)
        assert q["proposed"] not in ORIG
        assert (
            option(GRID, 4, objects, RADII, [*ORIG[:-1], q["proposed"]])["reason"]
            == "present"
        )
    for other in [(2.68, 1, 6), (1, 3, 6), (2.68, 3, 4)]:
        assert option(GRID, 4, [other, disk[1]], RADII, ORIG) is None
    assert option(GRID, 4, disk + [(5.6, 6, 2)], RADII, ORIG) is None
    with pytest.raises(ValueError, match="original"):
        option(GRID, 4, disk, RADII, [*ORIG, 100])


def test_no_surviving_move_is_not_a_zero_score():
    replies = [dict(action=i, raw=i, terminal=True) for i in ORIG]
    assert best(replies) == dict(live=0, score=None)
    replies[0]["terminal"] = False
    assert best(replies) == dict(live=1, score=0)
    q = compare([(1, 0, 1), (2, None, 0), (3, 3, None), (4, None, None)])
    assert q["wins"] == q["found"] == q["lost"] == q["neither"] == 1
    assert q["difference"]["mean"] == 1 and q["difference"]["ci"] is None


def test_children_can_improve_without_a_better_root():
    def event(count):
        return dict(
            terminal=False,
            raw=count * 28,
            old_count=count,
            old_points=count * 28,
            ticks=47,
        )

    a = dict(
        gain=1,
        target=dict(reason="swap"),
        old=event(0),
        new=event(1),
        base=dict(live=12, score=0),
        wall=dict(live=12, score=28),
    )
    b = dict(
        gain=30, target=None, base=dict(live=3, score=0), wall=dict(live=3, score=0)
    )
    r = summary([dict(episode=12, children=[a, b]), dict(episode=14, children=[])])
    assert r["two_drop"]["ties"] == 1 and r["two_drop"]["neither"] == 1
    assert r["replies"]["wins"] == r["replacement"]["with_old_pair"] == 1
    assert r["base_calls"] == 56 and r["audit_extra_calls"] == 2
    assert r["spot_delta"]["old_points"]["mean"] == 28
