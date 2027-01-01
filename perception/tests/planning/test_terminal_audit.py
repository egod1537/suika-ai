"""Synthetic outcomes and one small live replay for terminal-only auditing."""

from copy import deepcopy

import pytest

from planning.spatial.terminal_audit import WAITS, forecast, reason, report, view


def trials():
    data = []
    for i in range(64):
        q = dict(
            seed=1,
            turn=200,
            current=1,
            preview=2,
            final_action=0,
            trial_action=i,
            original=int(i < 7),
            plain16=int(i < 16),
            reserve16=int(8 <= i < 24),
            expanded=int(i < 3),
            predicted_live=int(i < 4),
            predicted_value=10.0 - i,
            max_speed=0.5,
        )
        for t in WAITS:
            q[f"points_{t}"] = 10
            q[f"live_{t}"] = int(t == 0)
        data.append(q)
    return data


@pytest.mark.parametrize(
    ("i", "classification"),
    [
        (None, "none"),
        (8, "proposal"),
        (4, "forecast"),
        (3, "cutoff"),
        (2, "selected_other"),
    ],
)
def test_ordered_failure_causes(i, classification):
    g = trials()
    if i is not None:
        for t in (16, 28):
            g[i][f"live_{t}"] = 1
    assert reason(g) == classification
    board = view(g, 64, 28)
    result = report([board], 28)
    assert result["reasons"] == {classification: 1}
    assert result["immediate_only"] == int(i is None)
    assert result["waits"]["28"]["narrow"] == int(i is not None)
    assert result["waits"]["28"]["preserved"] == int(i is not None)
    assert result["waits"]["28"]["higher"] == 0
    assert result["waits"]["55"]["any"] == 0
    assert result["speed"]["ge_half"]["predicted_survival"] == 1


def test_alignment_checks_and_stable_value_cutoff():
    g = trials()
    g[2]["predicted_value"] = g[1]["predicted_value"] - 0.0000001
    with pytest.raises(ValueError, match="shortlist"):
        forecast(g)
    g[2]["expanded"], g[3]["expanded"] = 0, 1
    forecast(g)
    with pytest.raises(ValueError, match="action budget"):
        view(g[1:], 64, 28)
    g[5]["live_28"] = 1
    with pytest.raises(ValueError, match="revival"):
        view(g, 64, 28)
    g[5]["live_16"] = 1
    first = view(g, 64, 28)
    with pytest.raises(ValueError, match="repeated"):
        report([first, deepcopy(first)], 28)
    g[0]["live_28"] = 1
    with pytest.raises(ValueError, match="original loss"):
        view(g, 64, 28)


def test_physical_final_probe_matches_interval_and_keeps_root():
    pytest.importorskip("merge_sim")
    from planning.spatial.futures import new_world, step
    from planning.spatial.terminal_grid import probe

    world, p = new_world()
    branch, _ = new_world()
    world.reset(7)
    for i in range(4):
        step(world, 80)
    before = world.state_hash()
    node = world.snapshot("exact")
    record = probe(branch, node, 80, world.score, 5)
    assert world.state_hash() == before
    _, gain, term, cut, info = step(world, 80)
    assert not cut
    assert record["live_16"] == int(not term)
    assert record["ticks_16"] == info["total_physics_ticks"]
    assert record["points_16"] == gain
