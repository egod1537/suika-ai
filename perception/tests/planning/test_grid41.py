import copy

import numpy as np
import pytest

from planning.grid41.collect import validate_row
from planning.grid41.design import (
    BINS,
    CLASSIC,
    NEAREST,
    PROFILE,
    allocation,
    grid,
    plan,
    read,
    world,
)


def test_grid_is_the_only_rule_change_and_assignment_is_disjoint():
    assert read(PROFILE) == read(CLASSIC) | {"action_bins": 41}
    cfg = plan()
    seeds = allocation()
    assert {k: len(v) for k, v in seeds.items()} == cfg["panels"]
    assert len(set().union(*seeds.values())) == 560
    assert len(set(NEAREST)) == BINS
    assert NEAREST[0] == 0 and NEAREST[-1] == 511
    np.testing.assert_array_equal(NEAREST, np.floor(np.linspace(0, 511, 41) + 0.5))


def test_actual_endpoints_and_matching_token_sequence():
    pytest.importorskip("merge_sim")
    w, p = world()
    old, _ = world(512)
    assert p.actions == 41
    diff = grid(old, 512)[list(NEAREST)] - grid(w)
    assert np.abs(diff).max() <= 5.16 / 511 / 2 + 0.000001
    for sim in (w, old):
        sim.reset(8311)
    for i in range(5):
        assert np.array_equal(w.observe()["global"][:10], old.observe()["global"][:10])
        w.step_classic_interval(drop_bin=i * 8, hold_ticks=28)
        old.step_classic_interval(drop_bin=NEAREST[i * 8], hold_ticks=28)


def test_tied_first_scores_and_bounded_lookahead():
    r = {
        "calls": [41, 20, 30, 100],
        "a": 0,
        "two": 2,
        "one": [10, 10, 8] + [-1e6] * 38,
        "deep": [[0, 40, 7, 7], [2, 8, 8, 4]],
        "current": 1,
        "next": 3,
        "predicted_points": 1,
        "predicted_end": False,
    }
    validate_row(r, 4)
    for update in (
        {"a": 2},
        {"two": 0},
        {"calls": [41, 20, 30, 110]},
        {"deep": [[1, 40, 7, 7], [2, 8, 8, 4]]},
        {"calls": [41, 10, 15, 50]},
        {"current": 6},
    ):
        with pytest.raises(ValueError):
            validate_row(r | update, 4)
    other = copy.deepcopy(r)
    other["one"] = [-1e6] * 41
    other.update(deep=[], calls=[41, 0, 0, 0], predicted_end=True, two=0)
    validate_row(other, 4)
