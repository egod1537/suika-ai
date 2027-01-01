"""Pair whole-game scores with independently replayed stage and lineage labels."""

from copy import deepcopy

import pytest

from planning.spatial.search_report import episode_record, join, summarize


def exercise():
    episodes = [
        dict(
            episode=i,
            seed=590 + i,
            score=27,
            drops=7,
            ticks=305,
            terminal=True,
            censored=False,
            top=False,
            clears=0,
            sha256="0" * 64,
        )
        for i in range(2)
    ]
    original = dict(
        games=2,
        mcts_games=1,
        settings=dict(profile="classic"),
        signature="a",
        draws=10000,
        arms=dict(g0=dict(episodes=episodes), m0=dict(episodes=episodes[:1])),
        differences={},
    )
    follow = dict(
        episodes=2,
        contract="b",
        arms=dict(g0=dict(episodes=deepcopy(episodes))),
        differences={},
    )
    replay = dict(source=dict(profile="classic", contract="b"), by_arm={})
    logged = []
    for a, d in original["arms"].items():
        group = []
        for q in d["episodes"]:
            group.append(
                dict(
                    arm=a,
                    seed=q["seed"],
                    score=27,
                    drops=7,
                    births=[],
                    clears=[],
                    ready={},
                    eligible={},
                    held={},
                    gameover=True,
                    live_through=6,
                    first_cycle_mass=22,
                    total_mass=22,
                    live_mass=19,
                    two_top_event=None,
                    ancestry={
                        "all": dict(
                            turns=7,
                            points=27,
                            own_points=9,
                            merged=3,
                            multi=1,
                            live_multi=0,
                        )
                    },
                )
            )
        logged.extend(group)
        replay["by_arm"][a] = summarize(group)
    return original, follow, replay, logged


def test_join_uses_smaller_mcts_panel_and_keeps_dropped_fruit_credit():
    obj, rows = join(*exercise())
    assert obj["mcts_games"] == 1 and obj["games"] == 2
    assert len(rows) == 3 and rows[0]["own_gain"] == 9 and rows[0]["other_gain"] == 18
    assert rows[0]["W_held"] is None and rows[0]["live_multi"] == 0


def test_rejects_replayed_end_and_unmatched_search_inputs():
    orig, follow, stages, rows = exercise()
    with pytest.raises(ValueError, match="duplicate"):
        join(orig, follow, stages, rows + rows[:1])
    with pytest.raises(ValueError, match="different order"):
        join(
            orig
            | {
                "arms": dict(
                    orig["arms"], m0={"episodes": follow["arms"]["g0"]["episodes"][1:]}
                )
            },
            follow,
            stages,
            rows,
        )
    follow["arms"]["g0"]["episodes"][0]["score"] -= 1
    with pytest.raises(ValueError, match="two versions"):
        join(orig, follow, stages, rows)
    for changed in (
        dict(held={"W": 7}),
        dict(live_through=7),
        dict(score=28),
        dict(live_mass=23),
    ):
        with pytest.raises(ValueError, match="unmatched replay"):
            episode_record("g0", orig["arms"]["g0"]["episodes"][0], rows[0] | changed)
