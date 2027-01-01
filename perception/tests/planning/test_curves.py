"""Checkpoints are observed knots. Budget comparisons do not extend past any run."""

import pytest

from planning.long_horizon.curves import AXES, common_budget, time_to_target


def series(knots):
    return [
        dict(epoch=i, mean=y, first=0.0, **{axis: x for axis in AXES})
        for i, (x, y) in enumerate(knots)
    ]


def test_t12_auc_previous_and_unequal_timestamps():
    a = series([(0, 100), (10, 130), (20, 150)])
    b = series([(5, 90), (8, 110), (14, 140), (25, 200)])
    report = common_budget([a, b], "elapsed_s")
    assert (report["first"], report["last"]) == (5, 20)
    p, q = report["runs"]
    assert q["at"] == 14 and q["lag"] == 6 and q["outcome"]["mean"] == 140
    assert p["normalized_auc"]["mean"] == pytest.approx((5 * 100 + 10 * 130) / 15)
    assert q["normalized_auc"]["mean"] == pytest.approx(
        (3 * 90 + 6 * 110 + 6 * 140) / 15
    )
    assert common_budget([a, b[-1:]], "total_decisions") is None
    assert (
        common_budget([a, a[-1:]], "total_drops")["runs"][0]["normalized_auc"] is None
    )
    with pytest.raises(ValueError):
        common_budget([a[::-1]], "total_ticks")


def test_t12_threshold_includes_censored_and_first_observed():
    a = series([(0, 100), (10, 90), (20, 120)])
    q = time_to_target(a, dict(score=105, first_clear=0.05))
    assert q["mean"]["observed"] and q["mean"]["at"]["added_decisions"] == 20
    assert q["mean"]["previous"]["added_ticks"] == 10
    assert not q["first"]["observed"] and q["first"]["at"]["total_ticks"] == 20
    assert (
        time_to_target(a, dict(score=97, first_clear=0.05))["mean"]["previous"] is None
    )
