from copy import deepcopy

import pytest

from experiment_runtime.contracts import Selection
from experiment_runtime.profiles import plan
from planning.state import seed_for
from planning.web_series import check


def test_cohorts_cannot_repeat_or_cross_suite():
    def batch(offset):
        return [
            dict(seed=seed_for("game", "web-test", 28131, offset + i), episode=i)
            for i in range(20)
        ]

    for offset in range(0, 100, 20):
        candidate = batch(offset)
        check(candidate, deepcopy(candidate), offset, "web-test", 28131)
        assert candidate[0]["episode"] == offset
        assert candidate[-1]["episode"] == offset + 19
        with pytest.raises(ValueError):
            check(batch(offset), batch(offset), offset, "web-validation", 28131)
    with pytest.raises(ValueError):
        check(batch(0), batch(20), 0, "web-test", 28131)


def test_bounded_batches_have_fixed_offsets():
    keys = dict(idempotency_key="k", checkpoint_id="a1")
    for part in range(1, 6):
        req = plan(
            Selection(config_id=f"web-rgb-cpu-test-{part}", **keys),
            "cli",
            "3" * 40,
            "j",
        )
        assert req.limits.max_episodes == 20
    with pytest.raises(ValueError):
        plan(Selection(config_id="web-rgb-cpu-test", **keys), "cli", "3" * 40, "j")
    all = plan(
        Selection(
            config_id="web-rgb-cpu-test", depends_on=[f"j{i}" for i in range(5)], **keys
        ),
        "cli",
        "3" * 40,
        "j",
    )
    assert all.limits.max_episodes == 100


def test_position_summary_includes_both_walls_and_only_completed_games():
    from planning.web_closed import placement_metrics

    good = dict(
        terminal=True,
        error=False,
        actions=[0, 0, 31, 32, 256, 511],
        length=6,
        tier_peak=9,
    )
    bad = dict(good, actions=[1], length=1, tier_peak=10)
    v = placement_metrics([good, dict(bad, error=True), dict(bad, terminal=False)])
    assert v["distinct_targets"] == 5 and v["tier_peak"] == 9
    assert sum(v[f"placement_{i:02}"] for i in range(16)) == 6
    assert [v[f"placement_{i:02}"] for i in [0, 1, 8, 15]] == [3, 1, 1, 1]
    for invalid in ([512], [-1], [False], [1.0]):
        with pytest.raises(ValueError, match="out-of-range"):
            placement_metrics([dict(bad, actions=invalid)])
    with pytest.raises(ValueError, match="incomplete"):
        placement_metrics([dict(good, length=7)])
