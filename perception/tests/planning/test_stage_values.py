"""Retrospective value probes must never use other copies of a held-out stream."""

import numpy as np
import pytest

from planning.spatial.diagnostics import geometry
from planning.spatial.stage_values import (
    FOLDS,
    auc,
    board_height,
    compare,
    features,
    folds,
    oof,
)


def test_grouping_ignores_row_order_and_isolates_duplicates():
    seeds = [i for i in range(24) for _ in range(5)]
    f = folds(seeds)
    assert set(f) == set(range(FOLDS))
    assert (f == folds(seeds[::-1])[::-1]).all()
    for x in set(seeds):
        assert len(set(f[np.asarray(seeds) == x])) == 1
    with pytest.raises(ValueError, match="insufficient"):
        folds(list(range(7)) * 4)


def test_validation_targets_never_reach_the_matching_fitting_fold():
    seeds = np.repeat(np.arange(32), 2)
    f = folds(seeds)
    x = np.column_stack((np.arange(len(f)), np.ones(len(f))))
    y = np.arange(len(f)) % 2
    original = oof(x, y, f)
    y[f == 3] = 1
    changed = oof(x, y, f)
    np.testing.assert_array_equal(original[f == 3], changed[f == 3])
    assert np.max(abs(original[f != 3] - changed[f != 3])) > 0.01
    with pytest.raises(ValueError, match="single-class"):
        oof(x, np.ones(len(f)), f)
    with pytest.raises(ValueError, match="bad value"):
        oof(x, np.arange(len(f)), f)


def test_cluster_counts_rare_outcomes_ties_and_incremental_information():
    y = np.array([1, 0, 1, 0])
    assert auc(y, np.full(4, 0.5)) == 0.5
    assert auc(y, y) == 1 and auc(y, 1 - y) == 0
    assert auc(np.ones(4), y) is None
    rows = [
        (s, y, dict(constant=[1], observed=[1, y])) for s in range(30) for y in (0, 1)
    ]
    result = compare(rows)
    assert result["seeds"] == 30 and result["n"] == 60
    assert result["metrics"]["constant"]["auc"] == 0.5
    assert result["metrics"]["observed"]["auc"] == 1
    stats = result["brier_reduction"]["observed_vs_constant"]
    assert stats["games"] == 30 and min(stats["ci"]) > 0.2
    rare = [r for r in rows if r[1]] + [rows[0]] * 23
    assert "metrics" not in compare(rare)
    assert "metrics" not in compare(rows[:15])


def test_feature_inputs_ignore_privileged_history_and_labels():
    d = geometry()
    b = dict(
        width=d["board_right"],
        height=board_height(),
        radii=d["radii"],
        current=4,
        next=2,
        danger=0.0,
        objects=[
            [0.3, 0.38, 9, 0.1, -0.2],
            [0.32, 0.047, 1, 0.5, -0.5],
            [0.7, 0.1, 5, 0.6, 0.3],
        ],
    )
    entry = dict(board=b, drop=166, score=1519, ticks=8123)
    valid = features(entry)
    assert valid["progress"] == [166, 512 + 2 + 32, 1519]
    assert valid["support_motion"][len(valid["spatial"]) :][:2] == [1, 2]
    assert (
        features(
            dict(entry, seed=123, trajectory="abcd", held={}, scores=[], future=441)
        )
        == valid
    )
    with pytest.raises(ValueError, match="dimensions"):
        features(dict(entry, board=dict(b, height=b["height"] * 2)))
