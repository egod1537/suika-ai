"""Pair whole-game scores with independently replayed stage and lineage labels."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.long_horizon.statistics import paired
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


def test_release_whole_episodes_and_score_deltas():
    public = Path(__file__).resolve().parents[3] / "docs/research/v01"
    p = public / "search-games.csv"
    doc = json.loads(p.with_suffix(".json").read_bytes())
    assert doc["rows_sha256"] == digest(p)
    with p.open(encoding="utf8", newline="") as src:
        games = list(csv.DictReader(src))
    assert len(games) == len({(q["arm"], q["seed"]) for q in games}) == 72
    assert (
        set(doc["arms"])
        == {r["arm"] for r in games}
        == {
            "random",
            "ppo",
            "g0",
            "g1",
            "g0_safe",
            "g1_safe",
            "next0",
            "next1",
            "m0",
            "m1",
        }
    )
    scores = {}
    for a, obj in doc["arms"].items():
        rows = sorted(
            (q for q in games if q["arm"] == a), key=lambda q: int(q["episode"])
        )
        assert len(rows) == (4 if a in ("m0", "m1") else 8)
        for row, e in zip(rows, obj["episodes"], strict=True):
            assert (int(row["seed"]), int(row["score"]), row["sha256"]) == (
                e["seed"],
                e["score"],
                e["sha256"],
            )
            assert int(row["own_gain"]) + int(row["other_gain"]) == e["score"]
            assert e["terminal"] and not e["censored"]
        scores[a] = [(int(q["seed"]), int(q["score"])) for q in rows]
    for d in doc["comparisons"].values():
        n = d["count"]
        estimate = paired(
            *[
                [v for k, v in sorted(scores[d[arm]][:n])]
                for arm in ("baseline", "treatment")
            ]
        )
        assert d["score"] == estimate
