"""Checkpoints are either crossed with fixed evaluation games or paired with seeds."""

from types import SimpleNamespace

import pytest

from experiment_runtime.experiments import preview

A, B = ("a" + c * 24 for c in ("1", "2"))


def plan(names, parents, seeds=None):
    options = SimpleNamespace(
        matrix=names,
        checkpoint_id=None,
        checkpoint_ids=parents,
        dataset_id="a" + "c" * 24,
        train_seeds=seeds,
        after=[],
    )
    return preview(options, "a" * 40)["items"]


def test_every_declared_hypothesis_has_recipes_or_explicit_reason():
    from experiment_runtime.profiles import RECIPES
    from experiment_runtime.studies import matrix

    m = matrix()
    planned = set(m["enabled"])
    held = set(m["disabled"])
    assert not planned & held
    assert planned | held == set(m["variants"])
    assert len(planned) == len(m["enabled"])
    assert all(reason.strip() for reason in m["disabled"].values())
    for name in planned:
        for stage in m["stages"]:
            assert f"nm-{name}-{stage}" in RECIPES


def test_response_reuses_frozen_screen_indices():
    items = plan(["nm-screen-policy"], [A, B])
    assert [i["seed"] for i in items] == [452923, 452923]
    assert [i["request"]["checkpoint_id"] for i in items] == [A, B]
    assert items[0]["config_hash"] == items[1]["config_hash"]
    assert all(not i["missing"] for i in items)
    assert items[0]["input_ids"]["dataset_id"] == items[1]["input_ids"]["dataset_id"]


def test_finetune_matches_one_parent_per_seed():
    items = plan(["nm-clean-pilot", "nm-noise-pilot"], [A, B], [41, 73])
    assert [(i["seed"], i["request"]["checkpoint_id"]) for i in items] == [
        (41, A),
        (73, B),
    ] * 2
    assert items[0]["request"]["dataset_id"] is None
    assert items[2]["request"]["dataset_id"] is not None


@pytest.mark.parametrize(
    "name,parents,seeds",
    [
        ("nm-screen-policy", [A, A], None),
        ("nm-screen-policy", [A, B], [41]),
        ("nm-a00-pilot", [A], None),
        ("nm-i01-pilot", [A, B], [41]),
        ("nm-clean-pilot", [A, B], [41, 41]),
        ("nm-clean-pilot", [A], [41, 73]),
    ],
)
def test_inconsistent_binding_is_rejected(name, parents, seeds):
    with pytest.raises(ValueError):
        plan([name], parents, seeds)


@pytest.mark.parametrize("name,other", [("ordinary", "mixed"), ("mixed", "ordinary")])
def test_independent_detector_matches_its_locked_parent(name, other):
    from experiment_runtime.contracts import Limits, Selection
    from experiment_runtime.profiles import RECIPES, input_kinds
    from experiment_runtime.profiles import plan as request
    from experiment_runtime.studies import matrix, resolve

    m = matrix()
    trial = m["detector_comparison"]
    key = f"p-{name}-locked"
    recipe = RECIPES["nm-" + key]
    assert input_kinds(recipe) == dict(
        dataset="vision-holdout", checkpoint="vision-model"
    )
    assert recipe["job_type"] == "perception_eval"
    e = resolve(m, key, "benchmark")["experiment"]
    assert e["frozen"] == {k: trial[name][k] for k in ("source", "detector")}
    first = Selection(
        config_id="nm-" + key,
        idempotency_key="plan",
        checkpoint_id=trial[name]["checkpoint"],
        dataset_id=A,
    )
    job = request(first, "cli", "d" * 40, "check")
    assert job.limits.max_wall_seconds == 600 and job.config_id == first.config_id
    for patch in (
        dict(checkpoint_id=trial[other]["checkpoint"]),
        dict(limits=Limits(max_wall_seconds=500)),
    ):
        with pytest.raises(ValueError, match="locked"):
            request(first.model_copy(update=patch), "cli", "d" * 40, "check")
    m["measurements"][key]["changes"]["motion.train"] = True
    with pytest.raises(ValueError, match="locked"):
        resolve(m, key, "benchmark")


def test_independent_web_cohort_cannot_reuse_previous_games():
    from experiment_runtime.studies import matrix, resolve

    m = matrix()
    a = m["measurements"]
    key = m["detector_comparison"]["capture"]
    for duplicate in (
        a["web-holdout"]["collection_seed"],
        a["screen-capture"]["collection_seed"],
        m["seeds"]["train"][0],
    ):
        for k in (key, "p-mixed-locked"):
            a[k]["collection_seed"] = duplicate
        for k in (key, "p-mixed-locked"):
            with pytest.raises(ValueError):
                resolve(m, k, "benchmark")
    m = matrix()
    m["detector_comparison"]["excluded_camera"].clear()
    with pytest.raises(ValueError, match="locked"):
        resolve(m, "p-ordinary-locked", "benchmark")
