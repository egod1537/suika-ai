"""Offline labels must not leak into the separate pre-drop criterion."""

import pytest

from planning.spatial.melon_boundary import WIDTH, encode, nearest, outcome, visible
from planning.spatial.melon_report import FULL, audit, bit, decode, describe


def test_visible_rule_needs_no_future_or_id():
    q = [(9, 0.5), (8, 2.5), (8, 3.5), (4, 1.5)]
    assert visible(q)
    assert not visible(q[1:])
    assert not visible(q[:2])
    assert not visible([*q, (9, 1)])
    assert not visible([*q, (10, 2.1)])
    assert nearest(q, [0, 1, 2]) == 0
    assert nearest(q[1:], [0, 1, 2]) is None


def test_merging_old_fruits_does_not_credit_the_new_drop():
    before = [{"type": k, "id": i} for i, k in enumerate((9, 8, 8), 1)]
    after = [{"type": 10, "id": 6}, {"type": 3, "id": 4}]
    events = [
        {
            "first": 2,
            "second": 3,
            "input_type": 8,
            "result_type": 9,
            "result_id": 5,
            "tick": 12,
            "points": 45,
        },
        {
            "first": 1,
            "second": 5,
            "input_type": 9,
            "result_type": 10,
            "result_id": 6,
            "tick": 13,
            "points": 55,
        },
    ]
    q = outcome(before, after, 3, events, False)
    assert q["second"] and q["watermelon"] and not q["safe_watermelon"]
    assert q["points"] == 100 and not q["own_melon"] and not q["own_watermelon"]


def sample():
    arm = "probe/7/28"
    probes = [
        {
            "second": i in (0, 1, 63),
            "watermelon": i in (0, 63),
            "live": i != 0,
            "safe_watermelon": i == 63,
            "own_melon": False,
            "own_watermelon": False,
            "points": 100 if i in (0, 63) else 45 if i == 1 else 0,
        }
        for i in range(WIDTH)
    ]
    row = {
        "arm": arm,
        "seed": 1003,
        "hold": 28,
        "token": 0,
        "drop": 65,
        "root": "r",
        "mass": 1024,
        "melons": 1,
        "pineapples": 2,
        "near": 1,
        "action": 63,
        "visible_anchor": 1,
        "second_anchor": 1,
        **encode(probes),
    }
    history = {
        **{f"in_{i}": v for i, v in enumerate((2, 0, 0, 0, 64))},
        **{f"end_{i}": v for i, v in enumerate([2] + [0] * 9 + [1])},
        "arm": arm,
        "first_high_stage_drop": "65",
        "pair_drop": "",
        "drops": 66,
        "total_mass": 1026,
        "closest_need": "0",
    }
    return row, {(arm, 1003): history}


def test_role_overlap_mask_polarity_and_exhaustive_count():
    row, stock = sample()
    decoded = decode(row)
    assert decoded["safe_watermelon"] == 1 << 63
    assert decoded["live"] == FULL - 1
    assert bit(decoded, "second", 1)
    report = describe([row], stock)
    a = report["visible"]["all"]
    assert a["both_anchors"] == 1
    assert a == report["second"]["all"]
    assert a["safe_watermelon"]["nearest"] == 0
    assert a["safe_watermelon"]["recorded"] == 1
    assert a["watermelon"]["slots"] == 2
    assert a["second"]["slots"] == 3
    assert report["visible"]["by_hold"]["0"]["n"] == 0
    for rows in ([], [row, row], [row | {"action": 1}], [row | {"second_anchor": 0}]):
        with pytest.raises(ValueError):
            audit(rows, stock)


@pytest.mark.parametrize(
    "update",
    [
        {"safe_watermelon": "0000000000000001"},
        {"own_melon": "0000000000000010"},
        {"near": None},
        {"second": "null"},
        {"points": "0 1 2"},
        {"points": " ".join(["0"] * 64)},
        {"mass": 1023},
        {"pineapples": 1},
    ],
)
def test_reject_changed_scores_or_anchor(update):
    with pytest.raises(ValueError):
        decode(sample()[0] | update)
