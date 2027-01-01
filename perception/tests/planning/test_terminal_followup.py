"""One-step retrospective diagnosis. Do not use future survival to select a bin."""

from copy import deepcopy

import pytest

from planning.spatial.terminal_followup import POOLS, STRATEGIES, choose, rows, summary


def positions():
    return [
        dict(
            trial_action=i,
            original=int(i == 222),
            live_16=int(i in (1, 6, 7, 8, 10, 15, 200)),
            points_16=10 if i == 200 else 9 if i == 1 else 3,
            **{k: int(i < 16) for k in POOLS},
        )
        for i in range(512)
    ]


def test_adjacent_preference_must_not_query_later_outcomes():
    g = positions()
    baseline = choose(g)
    assert baseline["observed"] == (222, 0) and baseline["grid512"] == (200, 512)
    assert baseline["plain16"] == (1, 16)
    assert baseline["plain16_1"][0] == 7 and baseline["plain16_1"][1] >= 16
    for q in g:
        q.update(live_28=int(q["trial_action"] == 10), points_55=999)
    assert choose(g) == baseline
    for q in g:
        q["live_16"] = 0
    assert {action for action, _ in choose(g).values()} == {222}
    g[222]["live_16"] = 1
    with pytest.raises(ValueError):
        choose(g)


def terminal():
    grid = positions()
    game = dict(seed=8, drops=66, trace=[dict(action=222)], score=772, ticks=3200)
    records = {}
    for a, _ in choose(grid).values():
        extra = 0 if a == 222 else 2
        records[str(a)] = dict(
            first=a,
            ticks=3200 + 12 * extra,
            actions=[a] + [12] * extra,
            tokens=[0] + [1] * extra,
            scores=[772] + [774] * extra,
            score_first=772,
            final_score=774 if extra else 772,
            final_hash="recorded",
            extra_drops=extra,
            additional_top=0,
            additional_clears=0,
            alive_1=int(extra > 0),
            alive_2=int(extra > 1),
            alive_5=0,
            alive_20=0,
        )
    return game, grid, records


def test_dies_on_third_drop_after_two_successful_moves():
    game, g, records = terminal()
    r = rows(0, game, g, records)
    assert len(r) == len(STRATEGIES)
    index = {x["method"]: x for x in r}
    assert index["observed"]["alive_1"] == 0 and index["grid512"]["alive_2"] == 1
    assert index["plain16"]["trace_sha256"] == index["uniform16"]["trace_sha256"]
    with pytest.raises(ValueError, match="incomplete"):
        summary(r + r)
    for update in (
        dict(extra_drops=3),
        dict(alive_2=0),
        dict(tokens=[0, 2, 1]),
        dict(scores=[772, 776, 774]),
    ):
        copy = deepcopy(records)
        copy["1"].update(update)
        with pytest.raises(ValueError):
            rows(0, game, g, copy)
