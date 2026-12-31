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
