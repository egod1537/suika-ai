"""Reconcile the three recorded tests without treating extra branches as new games."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.long_horizon.statistics import cluster_mean
from planning.spatial.proposal_report import METRICS, PAIRS, TRIALS, long_form, merge


def sample(names, cost=False):
    q = dict(index=9, episode=63, phase="danger", actions={}, values={}, calls=64)
    for key in names:
        q["actions"][key] = 54
        q["values"][key] = dict.fromkeys(METRICS, 0.0)
        if cost:
            q["values"][key]["planned_calls"] = 64
    return q


def inputs():
    return (
        sample(TRIALS[:7], True),
        sample(("next1", "next1_r", "interval", "interval_r")),
        sample(("base", "conditional")),
    )


def test_one_row_per_method_and_cost_of_its_reference():
    a, b, c = inputs()
    b["actions"]["interval_r"] = 55
    b["values"]["interval_r"]["score_20"] = 14
    a["values"]["interval"]["planned_calls"] = 52
    q = merge(a, b, c)
    results = long_form([q])
    assert len(results) == len(TRIALS) == 10
    assert {r["episode"] for r in results} == {63}
    assert {
        r["calls"] for r in results if r["method"] in ("interval", "interval_r")
    } == {52}
    assert sum(r["score_20"] for r in results) == 14
    with pytest.raises(ValueError, match="duplicate"):
        long_form([q, q])


def test_mismatched_methods_cannot_share_a_board_or_the_same_rollout():
    a, b, c = inputs()
    for bad in (
        c | {"calls": 63},
        c | {"episode": 9},
        c | {"actions": {"base": 110, "conditional": 54}},
    ):
        with pytest.raises(ValueError):
            merge(a, b, bad)
    for metric, value in (("score_20", 13), ("survived_20", 1), ("score_1", -1)):
        child = deepcopy(b)
        child["values"]["next1_r"][metric] = value
        with pytest.raises(ValueError, match="incompatible"):
            merge(a, child, c)
    b["actions"]["next1_r"] = 512
    with pytest.raises(ValueError):
        merge(a, b, c)


def test_public_development_contrasts_replay_without_duplicate_rollouts():
    path = (
        Path(__file__).resolve().parents[3]
        / "docs/research/v01/proposal-development.csv"
    )
    report = json.loads(path.with_suffix(".json").read_bytes())
    assert report["rows_sha256"] == digest(path)
    with path.open(newline="", encoding="utf8") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 840 * 10 and report["streams"] == 8
    episodes = {}
    observations = {}
    for r in records:
        key = int(r["index"])
        name = r["method"]
        action = int(r["action"])
        assert 0 <= action < 512 and 16 <= int(r["calls"]) <= 64
        values = {k: float(r[k]) for k in METRICS}
        assert observations.setdefault((key, action), values) == values
        item = episodes.setdefault(
            key,
            dict(
                index=key,
                episode=int(r["episode"]),
                phase=r["phase"],
                values={},
                actions={},
            ),
        )
        assert (item["episode"], item["phase"]) == (int(r["episode"]), r["phase"])
        assert name not in item["actions"]
        item["actions"][name] = action
        item["values"][name] = values
    assert (
        len(episodes) == 840 and len({r["episode"] for r in episodes.values()}) == 210
    )
    assert all(set(r["actions"]) == set(TRIALS) for r in episodes.values())
    for a, b in PAIRS:
        stored = report["contrasts"][b + "-" + a]
        assert stored["disagree"] == sum(
            r["actions"][a] != r["actions"][b] for r in episodes.values()
        )
        for metric in ("score_20", "survived_20"):
            deltas = [
                r["values"][b][metric] - r["values"][a][metric]
                for r in episodes.values()
            ]
            assert (
                cluster_mean([r["episode"] for r in episodes.values()], deltas)
                == stored["all"][metric]
            )
