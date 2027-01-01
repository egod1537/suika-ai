"""Rebuild timing comparisons from public rows and reject invalid pairs."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.long_horizon.collection_cost import TIMES, describe, records
from planning.long_horizon.statistics import paired
from planning.spatial.step_cost import summarize

PUBLIC = Path(__file__).resolve().parents[3] / "docs/research/v01"


def release(name):
    summary = json.loads((PUBLIC / (name + ".json")).read_bytes())
    path = PUBLIC / (name + ".csv")
    assert summary["rows_sha256"] == digest(path)
    with path.open(newline="", encoding="utf8") as src:
        return list(csv.DictReader(src)), summary


def test_pooled_and_episode_p95_have_different_denominators():
    blocks = [
        dict(
            index=0, seed=7, first="base", drops=3, base=[1000] * 3, online=[1200] * 3
        ),
        dict(index=1, seed=2, first="online", drops=1, base=[4000], online=[4000]),
    ]
    p, r = summarize(blocks)
    assert len(p) == 2
    total = r["by_first"]["both"]
    assert total["base"]["p95_us"] == pytest.approx(3.55)
    assert total["online"]["p95_us"] == pytest.approx(3.58)
    assert r["mean_of_paired_p95_us"]["delta"] == pytest.approx(0.1)
    for bad in [
        dict(seed=7),
        dict(index=3),
        dict(first="base"),
        dict(online=[0]),
        dict(drops=3),
    ]:
        with pytest.raises(ValueError):
            summarize([blocks[0], {**blocks[1], **bad}])


def test_release_order_and_paired_cost():
    rows, d = release("step-cost")
    assert len(rows) == len({r["seed"] for r in rows}) == 128
    assert [r["first"] for r in rows] == ["base", "online"] * 64
    assert all(len(r["journal"]) == 64 for r in rows)
    assert d["by_first"]["both"]["drops"] == sum(int(r["drops"]) for r in rows)
    for k, obj in d["by_first"].items():
        chosen = [r for r in rows if k == "both" or r["first"] == k]
        assert obj["episodes"] == len(chosen)
        assert obj["drops"] == sum(int(r["drops"]) for r in chosen)
        assert obj["p95_relative"] == pytest.approx(
            obj["online"]["p95_us"] / obj["base"]["p95_us"] - 1
        )
    assert (
        paired(
            *[
                [float(r[f"{field}_p95_us"]) for r in rows]
                for field in ("base", "online")
            ]
        )
        == d["mean_of_paired_p95_us"]
    )


def test_rollout_measurements_need_all_epochs_and_no_errors():
    model = dict(
        job="toy",
        seed=7,
        design=dict(stage=3, arm="b", begin_epoch=1, end_epoch=2),
        run=dict(strategy=dict(feature_mode="none", reward_mode="potential")),
    )
    good = dict(
        epoch=2,
        decisions=4096,
        drops=2048,
        invalid=0,
        errors=0,
        physics_ticks=99999,
        spatial_s=0.01,
        collect_s=0.41,
        physics_s=0.2,
        actor_s=0.2,
        learner_s=0.1,
    )
    data = records(model, [good])
    assert describe(data)["pooled_ratio"] == pytest.approx(0.025)
    with pytest.raises(ValueError):
        describe(data + data)
    for change in [
        dict(epoch=1),
        dict(errors=1),
        dict(collect_s=0.01),
        dict(spatial_s=float("nan")),
        dict(drops=512),
    ]:
        with pytest.raises(ValueError):
            records(model, [{**good, **change}])


def test_collection_cost_is_reproducible_by_stage_and_reward():
    rows, d = release("collection-cost")
    training = PUBLIC / "training-runs.json"
    assert digest(training) == d["training_sha256"]
    models = {m["job"]: m for m in json.loads(training.read_bytes())["models"]}
    rebuilt = defaultdict(list)
    group = defaultdict(list)
    for row in rows:
        for key in (
            "epoch",
            "decisions",
            "drops",
            "physics_ticks",
            "train_seed",
            "stage",
        ):
            row[key] = int(row[key])
        for key in TIMES:
            row[key] = float(row[key])
        model = models[row["job"]]
        assert row["stage"] == model["design"]["stage"]
        assert row["arm"] == model["design"]["arm"]
        assert row["reward"] == model["run"]["strategy"]["reward_mode"]
        assert row["train_seed"] == model["seed"]
        rebuilt[row["job"]].append(dict(row, errors=0, invalid=0))
        group[f"p{row['stage']}-{row['reward']}"].append(row)
    assert set(rebuilt) == set(models)
    assert [r for job in models for r in records(models[job], rebuilt[job])] == rows
    assert describe(rows) == d["totals"]
    assert {key: describe(block) for key, block in group.items()} == d["groups"]
