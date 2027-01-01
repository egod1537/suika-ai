"""Offer values use only the public spawn distribution at the first decision."""

import numpy as np
import pytest

from planning.spatial.conditional_value import decide, order, revalue, tail_table
from planning.spatial.futures import new_world, step
from planning.spatial.next_search import CHILDREN, PRIOR, tail_values
from planning.spatial.search import DEFAULT


def test_conditional_actions_never_choose_a_known_loss():
    a = [[6, 6, 6, 6, 6], [0, 0, 10, 10, 0], [999] * 5]
    result = order(a, [True, True, False], [0.2] * 5)
    assert result["actions"] == [0, 0, 1, 1, 0]
    assert result["premium"] == pytest.approx(1.6)
    assert result["value"] == pytest.approx(6)
    assert result["probability"] == pytest.approx(0.4)
    assert order(a, [True, True, False], [0, 0, 0, 1, 0])["premium"] == 0
    assert order(a, [False] * 3, [0.2] * 5)["fixed"] == 2
    assert order([[0, 3], [3, 3]], [True, True], [0.5, 0.5])["actions"] == [1, 1]


def test_contingent_reply_changes_root_only_after_averaging_and_feasibility():
    def branch(code, flat, spike, live=True):
        table = np.array([[flat] * 5, [0, 0, 0, 0, spike]] + [[0] * 5] * (CHILDREN - 2))
        vals = table @ np.array([0.2] * 5)
        first = dict(
            action=code,
            first=0,
            replies=[
                dict(action=i, terminal=not live, value=v) for i, v in enumerate(vals)
            ],
            live_replies=CHILDREN if live else 0,
            value=(1 - PRIOR) * flat,
            second=0,
        )
        return first, revalue(first, table, [0.2] * 5)

    early, new = zip(
        branch(100, 6, 6), branch(200, 5, 12), branch(300, 55, 0, False), strict=True
    )
    assert decide(early, new, 100)["action"] == 200
    assert new[1]["value"] == pytest.approx((1 - PRIOR) * 6.4)
    assert new[1]["replies_by_kind"] == [0, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="beam"):
        decide(early, new, 200)
    with pytest.raises(ValueError, match="baseline"):
        revalue(early[0], np.ones((CHILDREN, 5)), [0.2] * 5)


def test_kind_average_matches_original_and_cannot_see_realized_queue():
    w, p = new_world()
    w.reset(1009)
    boards = [step(w, a)[0] for a in (56, 301, 254, 128)]
    danger = w.frame_state()["danger_line"]
    actual = tail_table(boards, p, danger, DEFAULT)
    poisoned = [b | {"global": b["global"].copy()} for b in boards]
    for b in poisoned:
        b["global"][: 2 * p.S] = np.nan
    np.testing.assert_array_equal(actual, tail_table(poisoned, p, danger, DEFAULT))
    np.testing.assert_allclose(
        actual @ p.spawn, tail_values(boards, p, danger, 2, DEFAULT), atol=1e-12, rtol=0
    )
    with pytest.raises(ValueError):
        order(actual, [True] * len(boards), [0] * 5)
    with pytest.raises(ValueError):
        order(actual, [True] * len(boards), [0.2, 0.2, 0.2, 0.6, -0.2])
