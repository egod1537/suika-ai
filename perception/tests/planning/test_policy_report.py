"""The public snapshot comparison must use the prescribed actor, split and units."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from perception.data.schemas import digest
from planning.long_horizon.policy_comparison import bootstrap
from planning.long_horizon.policy_report import (
    COHORT,
    FIELDS,
    LABELS,
    LEVELS,
    matched_models,
    records,
)


def test_unique_final_actors_only_and_unchanged_policy_hash():
    job = "j" + "2" * 16
    actor = "1" * 64
    record = dict(
        job=job,
        design=dict(arm="b", stage=3, selection="fixed_last"),
        seed=101041,
        hashes=dict(actor=actor),
    )
    cohort = ("s0", "b3")
    policies = {
        "s0-101041": dict(job="j" + "0" * 16, sha="a" * 64),
        "b3-101041": dict(job=job, sha=actor),
    }

    def check(models, chosen=policies):
        matched_models(dict(models=models), cohort, [101041], chosen)

    check([record])
    for items in (
        [],
        [record, record],
        [record | {"seed": 101073}],
        [record | {"hashes": {"actor": "b" * 64}}],
    ):
        with pytest.raises(ValueError):
            check(items)
    altered = deepcopy(record)
    altered["design"]["selection"] = "best"
    with pytest.raises(ValueError):
        check([altered])
    with pytest.raises(ValueError):
        check([record], {"b3-101041": policies["b3-101041"]})


def test_public_observations_are_per_root_and_training_seed():
    roots = [
        dict(index=3, episode_seed=10, split="val", phase="mid", state_hash="excluded")
    ]
    actions = {"d3": np.array([[0], [511]])}
    values = {"d3": np.zeros((2, 1, len(LABELS)))}
    values["d3"][1, 0, LABELS.index("score_20")] = 13.5

    def export():
        return records(roots, ("d3",), [101041, 101073], values, actions)

    a, b = export()
    assert set(FIELDS).issubset(a) and "state_hash" not in a
    assert (a["action"], a["score_20"], a["train_seed"]) == (0, 0, 101041)
    assert (b["action"], b["score_20"], b["train_seed"]) == (511, 13.5, 101073)
    for invalid in (np.array([[0], [512]]), np.array([[0.2], [1.7]]), np.array([[0]])):
        with pytest.raises(ValueError):
            records(roots, ("d3",), [101041, 101073], values, {"d3": invalid})
    roots[0]["split"] = "test"
    with pytest.raises(ValueError, match="development"):
        export()


RELEASED = Path(__file__).resolve().parents[3] / "docs/research/v01"


@pytest.mark.parametrize(
    "phase", [v for v in (3, 4) if (RELEASED / f"policy-p{v}.csv").is_file()]
)
def test_crossed_root_comparison_matches_the_actual_report(phase):
    path = RELEASED / f"policy-p{phase}.csv"
    report = json.loads(path.with_suffix(".json").read_bytes())
    assert report["rows_sha256"] == digest(path)
    with path.open(newline="", encoding="utf8") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 840 * len(COHORT) * len(LEVELS[phase])
    assert set(r["split"] for r in rows) == {"train", "val"}
    keys = {(r["policy"], int(r["train_seed"]), int(r["index"])): r for r in rows}
    assert len(keys) == len(rows)
    indices = sorted({int(q["index"]) for q in rows})
    roots = [int(keys["s0", COHORT[0], i]["episode_seed"]) for i in indices]
    assert len(indices) == 840 and len(set(roots)) == 210
    values = {}
    variables = ("score_20", "score_50", "survived_50")
    for a in LEVELS[phase]:
        items = [[keys[a, s, i] for i in indices] for s in COHORT]
        assert all(roots == [int(r["episode_seed"]) for r in group] for group in items)
        values[a] = np.array(
            [[[float(r[k]) for k in variables] for r in group] for group in items]
        )
        for col, field in enumerate(variables):
            assert values[a][:, :, col].mean() == pytest.approx(
                report["means"][a]["values"][field]
            )
    for pair, info in report["paired"].items():
        new, base = pair.split("-")
        out = bootstrap(roots, values[new] - values[base])
        for col, name in enumerate(variables):
            q = info["effects"][name]
            np.testing.assert_allclose(out["ci"][col], q["ci"], rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(
                out["per_seed"][:, col], q["per_seed"], atol=1e-12
            )
