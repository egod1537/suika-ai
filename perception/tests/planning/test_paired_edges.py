import base64

import numpy as np
import pytest

from planning.spatial.paired_edges import compare, locations
from planning.spatial.schedule_audit import SEEDS, schedule


@pytest.mark.parametrize("n", [64, 512])
def test_contact_sides_are_distinct_and_keep_the_same_kind_center(n):
    legal = np.arange(n)
    x = np.linspace(0.6, 5.6, n)
    radii = (0.23, 0.3, 0.42, 0.48)
    balls = [(2.5, 2, 1), (3.24, 2, 2)]
    sample = locations(legal, x, 1, balls, radii)
    actions = sample["actions"]
    assert (
        actions["k_center"]
        < actions["k_edge"]
        < actions["plus_edge"]
        < actions["plus_center"]
    )
    assert actions["plus_edge"] == actions["k_edge"] + 1
    assert locations(legal, x, 1, balls[::-1], radii) == sample
    assert locations(legal, x, 1, balls[:1], radii) is None
    assert locations(legal, x, 1, [(2, 2, 1), (4, 2, 2)], radii) is None


def test_no_surviving_move_is_reported_separately_from_zero_points():
    row = compare([None, None, 2, 0], [None, 10, None, 3])
    assert (row["a_only"], row["b_only"], row["neither"], row["both"]) == (1, 1, 1, 1)
    assert row["paired"]["delta"] == 3
    assert compare([None], [10])["paired"] is None


def test_periodic_expansion_count_and_calls_per_drop():
    def cohort(arms):
        return {
            (k + "/7/28", s): dict(
                turns="8",
                checks="64",
                changed="1",
                expanded="2",
                birth="",
                clear="",
                actions_b64=base64.b64encode(bytes(8)),
                end="danger_line",
                score="100",
            )
            for k in arms
            for s in SEEDS
        }

    first = cohort(["w1", "3:w1"])
    second = cohort(["danger", "periodic"])
    report = schedule(first, second)
    assert report["arms"]["danger"]["calls_per_turn"] == 8
    assert report["effects"]["danger-periodic"]["delta"] == 0
    second["periodic/7/28", 1001]["expanded"] = "3"
    with pytest.raises(ValueError, match="expansion"):
        schedule(first, second)
