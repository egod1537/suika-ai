"""Selection of the sensor pair never sees locked, P4 or additional seed outcomes."""

from copy import deepcopy

import pytest

from experiment_runtime.contracts import digest_obj
from planning.long_horizon.screen_report import (
    ANALYSIS,
    NAMES,
    PROTOCOL,
    TAGS,
    panel,
    select,
    validate,
)


def fresh():
    env = panel(PROTOCOL, "stage", replicate=2)
    report = dict(
        panel="stage",
        replicate=2,
        protocol=digest_obj(PROTOCOL),
        analysis=digest_obj(ANALYSIS),
        arms={},
        models=[],
    )
    rows = []
    for k, points in (("b1", 900), ("b4", 500), ("b6", 650), ("b7", 700)):
        report["arms"][k + "-3"] = dict(overall=dict(mean=points))
        tag = TAGS[k]
        for i, train in enumerate(ANALYSIS["spatial"]["seed_order"]):
            name = f"{tag}-{train}"
            report["models"].append(
                dict(
                    tag=tag,
                    train_seed=train,
                    job=name,
                    parent="parent-" + name,
                    actor="actor-" + name,
                )
            )
            for s in env:
                rows.append(
                    dict(
                        job=name,
                        tag=tag,
                        train_seed=train,
                        mode="clean",
                        seed=s,
                        score=points if i < 3 else 9000 if k == "b4" else 0,
                    )
                )
    return report, rows


def test_selection_excludes_baseline_and_computes_means_on_the_first_three_replicates():
    report, rows = fresh()
    picked = select(report, rows)
    assert picked["winner"] == "b7"
    assert picked["models"]["b7"]["tag"] == "c3"
    assert picked["models"]["b1"]["tag"] == "d3"
    assert {x["train_seed"] for x in picked["models"].values()} == {101041}
    from planning.long_horizon.screen_report import match_sensor

    sensor = dict(
        panel="sensor",
        analysis=picked["analysis"],
        models=list(picked["models"].values()),
    )
    match_sensor(picked, sensor)
    changed = deepcopy(sensor)
    changed["models"][1]["actor"] = "different"
    with pytest.raises(ValueError, match="policies differ"):
        match_sensor(picked, changed)
    for invalid in (
        report | dict(panel="test"),
        report | dict(replicate=3),
        report | dict(analysis="changed"),
    ):
        with pytest.raises(ValueError):
            select(invalid, rows)
    for invalid in (rows[1:], rows + rows[:1], [rows[0] | dict(score=1)] + rows[1:]):
        with pytest.raises(ValueError):
            select(report, invalid)


def frame():
    q = dict(
        episode=0,
        tick=50,
        objects=4,
        matched=2,
        missing=2,
        extra=1,
        xy_error=0.12,
        bad_type=1,
        rejected=0,
        e_reference=0.3,
        e_estimated=0.5,
        reference=0,
        estimated=1,
        both_drop=True,
        identical=False,
        within=True,
        wait_flip=False,
        delta_x=0.02,
        total_variation=0.15,
        sensor_ms=0.4,
    )
    q.update({k + "_absolute_error": 0.1 for k in NAMES})
    stat = dict(
        windows=2,
        unknown=1,
        eligible=1,
        episodes_with_estimate=1,
        both_drop=1,
        missed=2,
        objects=4,
        matched=2,
        extra=1,
        rejected=0,
        identical=0,
        delta_x=0.02,
        within=1,
        wait_flip=0,
        total_variation=0.15,
        coverage=0.5,
        e_mae=0.2,
        class_error=0.5,
        mean_position_error=0.06,
        latency_ms=[0.4] * 3,
        component_mae={k: 0.1 for k in NAMES},
    )
    return q, stat


def test_unknown_windows_stay_in_coverage_and_type_error_uses_matched_objects():
    record, summary = frame()
    validate([record], summary)
    for bad in (
        dict(unknown=0),
        dict(matched=3),
        dict(class_error=0.25),
        dict(coverage=1),
        dict(latency_ms=[0.4, 0.5, 0.6]),
    ):
        with pytest.raises(ValueError):
            validate([record], summary | bad)
    for bad in (
        dict(estimated=512),
        dict(missing=3),
        dict(identical=True),
        dict(matched=3),
        dict(total_variation=1.7),
    ):
        with pytest.raises(ValueError):
            validate([record | bad], summary)
    with pytest.raises(ValueError):
        validate([record, deepcopy(record)], summary)
