import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from perception.data.schemas import digest
from planning.long_horizon.behavior import (
    CUTS,
    INDEX,
    common,
    debug_counts,
    extensions,
    paired_report,
    tick_sum,
)
from planning.long_horizon.inventory_report import source
from planning.long_horizon.panel_audit import CLEAN
from planning.long_horizon.panels import comparisons, pooled
from planning.spatial.config import NAMES, StrategyConfig
from planning.spatial.score_balance import SCORES

OUT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def event(key, turn, rank, *parents):
    return {
        "drop": turn,
        "tick": turn,
        "id": key,
        "parents": parents,
        "kind": rank + 1,
        "points": SCORES[rank],
        "clear": rank == 10,
    }


def test_extensions_count_children_once_and_distinguish_previous_drops():
    history = [
        event("a", 1, 0),
        event("b", 1, 0),
        event("c", 1, 1, "a", "b"),
        event("d", 2, 2, "c"),
        event("e", 2, 3, "d"),
    ]
    out, levels = extensions(history, 3)
    assert out.tolist() == [[1, 3, 5], [1, 2, 16], [0, 0, 0]]
    assert levels == {0: 2, 1: 1, 2: 1, 3: 1}
    for extra in [
        event("f", 3, 1, "b"),
        event("f", 3, 4, "e", "e"),
        event("g", 3, 3, "e"),
        event("e", 3, 2),
        event("f", 1, 4, "e"),
        event("f", 3, 0, "z"),
    ]:
        with pytest.raises(ValueError, match="merge history"):
            extensions(history + [extra], 3)
    q, _ = extensions(
        [event("a", 1, 9), event("b", 1, 9), event("c", 1, 10, "a", "b")], 1
    )
    assert q.tolist() == [[1, 3, 176]]


def test_pair_matching_excludes_overlap_and_does_not_link_an_actual_merge():
    frame = {
        "stage": "before",
        "drop": 1,
        "estimated": False,
        "objects": [{"kind": 2}] * 5,
        "pairs": [
            {"i": 0, "j": 1, "matched": True, "blockers": 0},
            {"i": 3, "j": 4, "matched": True, "blockers": 2},
        ],
    }
    counts = debug_counts([frame], Counter({2: 3}), [20])
    assert counts[2] == {"possible": 2, "matched": 2, "unblocked": 1, "actual": 3}
    with pytest.raises(ValueError, match="pre-drop"):
        debug_counts([frame], Counter(), [21])
    frame["pairs"][1]["i"] = 0
    with pytest.raises(ValueError, match="one-to-one"):
        debug_counts([frame], Counter(), [20])


def test_earlier_terminal_action_included_and_last_points_reported():
    def game(tokens):
        return {
            0: [
                {
                    "seed": 1,
                    "tokens": tokens,
                    "mat": np.repeat(np.array(tokens)[:, None], len(INDEX), axis=1),
                }
            ]
        }

    a, b = game([1, 3]), game([1, 3, 2])
    (row,) = common("pair", a, b)
    assert row["turns"] == 2 and row["new_last_points"] == 3
    assert row["base_points"] == row["new_points"] == 2
    with pytest.raises(ValueError, match="prefix"):
        list(common("pair", a, game([1, 2, 3])))
    vals = np.array([[0.012345678], [0.87654321]], dtype=np.float32)
    ticks = np.array([16, 53])
    expected = sum(float(x[0] * int(t)) for x, t in zip(vals, ticks, strict=True))
    assert tick_sum(vals.astype(float), ticks)[0] == expected


@pytest.mark.parametrize(
    "label", [name for name in CLEAN if (OUT / (name + ".json")).exists()]
)
def test_recalculate_behavior_from_public_games_and_matched_means(label):
    data, groups = source(OUT, label)
    path = OUT / (label + "-behavior.csv")
    doc = json.loads(path.with_suffix(".json").read_bytes())
    assert doc["games_sha256"] == data["games_sha256"]
    assert doc["rows_sha256"] == digest(path)
    assert doc["weights"] == dict(zip(NAMES, StrategyConfig().weights, strict=True))
    with path.open(newline="", encoding="utf8") as src:
        rows = list(csv.DictReader(src))
    obtained = paired_report(rows, data["pairs"], groups)
    for k, r in obtained.items():
        quoted = doc["pairs"][k]
        assert r.keys() == quoted.keys()
        for key in ("games", "train", "decisions_per_side"):
            assert r[key] == quoted[key]
        for name in INDEX:
            for col, val in r["values"][name].items():
                np.testing.assert_allclose(
                    val, quoted["values"][name][col], rtol=1e-10, atol=1e-12
                )
    with pytest.raises(ValueError, match="action counts"):
        paired_report(rows[1:], data["pairs"], groups)
    # The spatial aliases share actors with long-horizon comparisons.
    list(comparisons(groups))
    assert groups.keys() == doc["arms"].keys()
    for tag, training in groups.items():
        games = pooled(training)
        arm = doc["arms"][tag]
        assert set(arm["material"]) == set(map(str, CUTS))
        bands = list(arm["material"].values())
        assert sum(b["decisions"] for b in bands) == sum(g["drops"] for g in games)
        assert sum(b["ticks"] for b in bands) == sum(g["ticks"] for g in games)
        assert arm["material"]["0"]["games"] == len(games)
        for field, weight, prefix, source_weight in [
            ("per_decision", "decisions", "drop_mean_", "drops"),
            ("by_ticks", "ticks", "time_mean_", "ticks"),
        ]:
            for k in NAMES:
                total = sum(b[field][k] * b[weight] for b in bands if b[weight])
                logged = sum(float(g[prefix + k]) * g[source_weight] for g in games)
                assert total == pytest.approx(logged, abs=1e-7)
        for k, src in [
            ("points", "score"),
            ("merges", "merges"),
            ("extensions", "same_drop_extensions"),
        ]:
            total = sum(
                b["per_decision"][k] * b["decisions"] for b in bands if b["decisions"]
            )
            assert total == pytest.approx(sum(int(g[src]) for g in games), abs=1e-7)
        for seed, records in training.items():
            counts = arm["first_game_by_seed"][str(seed)]
            assert len(counts) == 11
            assert sum(z["actual"] for z in counts.values()) == int(
                records[0]["merges"]
            )
            assert all(
                z["possible"] >= z["matched"] >= z["unblocked"] >= 0
                for z in counts.values()
            )
