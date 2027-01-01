"""Hold clocks and candidate sets must stay distinct in terminal reports."""

import pytest

from planning.spatial.coverage_report import describe_grid, ranges, wall_rows


def test_compact_ranges_keep_singletons_and_full_endpoints():
    assert ranges([]) == ""
    assert ranges([0, 1, 6, 8, 9, 10, 511]) == "0-1 6 8-10 511"
    assert ranges(range(512)) == "0-511"
    for bad in ([1, 1], [3, 2], [-1], [512]):
        with pytest.raises(ValueError):
            ranges(bad)


def test_each_held_grid_is_a_subset_of_the_preceding_grid():
    records = [
        dict(
            original=int(i == 3),
            seed=12,
            turn=170,
            current=3,
            preview=1,
            plain16=int(i < 16),
            reserve16=int(i < 16),
            uniform16=int(i < 16),
            live_0=1,
            live_16=int(i < 3),
            live_28=int(i == 2),
            live_55=0,
        )
        for i in range(512)
    ]
    observation = dict(
        index=1,
        action=3,
        seed=12,
        turn=170,
        speed=0.9,
        trials={str(k): dict(live=n) for k, n in ((0, 512), (16, 3), (28, 1), (55, 0))},
    )
    r = describe_grid(observation, records)
    assert [r["bins_" + k] for k in ("0", "16", "28", "55")] == [
        "0-511",
        "0-2",
        "2",
        "",
    ]
    records[2]["live_28"] = 0
    records[4]["live_28"] = 1
    with pytest.raises(ValueError):
        describe_grid(observation, records)


def test_no_replacement_is_distinct_from_observed_zero_gain():
    child = dict(
        first=23,
        gain=0,
        base=dict(live=0, score=None),
        wall=dict(live=0, score=None),
        target=None,
    )
    (row,) = wall_rows([dict(index=10, episode=23, children=[child])])
    assert row["gain"] == 0 and row["base_score"] is None
    assert row["new_action"] is None and row["old_raw"] is None
