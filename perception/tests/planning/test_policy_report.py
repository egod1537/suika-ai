"""The public snapshot comparison must use the prescribed actor, split and units."""

from copy import deepcopy

import numpy as np
import pytest

from planning.long_horizon.policy_report import FIELDS, LABELS, matched_models, records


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
