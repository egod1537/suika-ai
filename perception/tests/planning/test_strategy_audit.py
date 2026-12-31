"""Descriptive replay never generates optimizer inputs."""

import time
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment_runtime.profiles import RECIPES, input_kinds
from experiment_runtime.studies import CLASSIC, matrix, resolve
from planning.strategy_audit import relations, replay


def test_obstruction_contact_and_wedged_are_order_independent():
    p = SimpleNamespace(radii=[0.2, 0.5])
    row = np.array([[0.5, 2.0, 1], [1.2, 2.0, 0], [1.9, 2.0, 1]])
    for xs in (row, row[::-1], row * np.array([-1, 1, 1])):
        assert relations(xs, p, 0.06, 0.32) == dict(
            pairs=1, accessible=0, contacts=2, touching=0, wedged=1
        )
    row[1, 1] += 0.21
    assert relations(row, p, 0.06, 0.32)["accessible"] == 1
    assert not any(relations([], p, 0.06, 0.32).values())
    assert relations([[0, 1, 0], [0.45, 1, 0]], p, 0.06, 0.32)["touching"] == 1
    with pytest.raises(ValueError):
        relations([[1, 1, -1]], p, 0.06, 0.32)


def test_diagnostics_requires_registered_scores():
    assert input_kinds(RECIPES["nm-audit-fixed"]) == {"dataset": "scores"}
    assert (
        RECIPES["nm-audit-wait"]["options"]["study"]["env"]["hold_mode"] == "drop_wait"
    )


@pytest.mark.parametrize("timing", ["fixed", "wait"])
def test_replay_verifies_public_timing_ledger_and_seeds(timing, monkeypatch):
    Simulator = pytest.importorskip("merge_sim").Simulator
    from planning import study_eval

    study = resolve(matrix(), "audit-" + timing, "benchmark")
    study["env"]["decision_limit_eval"] = 12
    actor = SimpleNamespace(spec=SimpleNamespace())

    def act(*args, armed, successive, **kw):
        return [514 if timing == "wait" and armed and not successive else 72]

    monkeypatch.setattr(study_eval, "decision", act)
    row = study_eval.play((study, 2, "demo", time.monotonic() + 30), actor=actor)

    def inspect(r):
        return replay(r, study, Simulator(CLASSIC), lambda: False)

    ok = inspect(row)
    assert ok["inventory"] == row["inventory"]
    assert sum(ok["inventory"]["drop_counts"]) == row["drops"]
    with pytest.raises(ValueError, match="inventory drift"):
        inspect(dict(row, inventory={}))
    legacy = {k: v for k, v in row.items() if k != "inventory"}
    assert inspect(legacy)["inventory"] == ok["inventory"]
    assert ok["totals"]["samples"] == 12 and ok["final"]["score"] == row["score"]
    with pytest.raises(ValueError, match="trace"):
        inspect(dict(row, split="test_locked"))
    with pytest.raises(ValueError, match="summary"):
        inspect(dict(row, score=row["score"] + 1))
    changed = deepcopy(row)
    changed["durations"][0] += 1
    with pytest.raises(ValueError, match="drift"):
        inspect(changed)
    changed = deepcopy(row)
    changed["actions"][0] = 512
    with pytest.raises(ValueError, match="illegal"):
        inspect(changed)


def test_training_geometry_is_pinned_and_separate_from_scores():
    assert input_kinds(RECIPES["nm-audit-late"]) == {"dataset": "vision-dataset"}
    m = matrix()
    e = resolve(m, "audit-late", "benchmark")["experiment"]
    assert e["split"] == "train" and len(e["sources"]) == e["max_games"]
    assert e["sources"] == m["measurements"]["rare-web"]["sources"]
    assert not any("actions" in r for r in e["sources"])
    for change in (
        dict(split="val"),
        dict(training_collection="audit-late"),
        dict(max_games=2),
        dict(track_after_drops=[10, 10]),
    ):
        altered = deepcopy(m)
        altered["measurements"]["audit-late"].update(change)
        with pytest.raises(ValueError):
            resolve(altered, "audit-late", "benchmark")


def test_first_top_exposure_uses_actual_drop_counts_and_censors():
    from planning.strategy_audit import FirstTop

    p = SimpleNamespace(K=3, width=6, height=8, radii=[0.1, 0.4, 1.0])
    tracker = FirstTop(p, [10, 30])
    assert tracker.summary() is None

    def step(drop, tick, board, *events):
        tracker.step(
            dict(turn=drop, total_physics_ticks=tick, merge_events=events),
            np.array(board).reshape(-1, 3),
        )

    event = dict(input_type=1, result_type=2, x=3.0, y=4.0, tick=10)
    step(8, 12, [[2.4, 2.4, 2]], event)
    step(8, 41, [[2.1, 2.4, 2]])
    step(18, 312, [[1.0, 2.0, 2], [4.2, 2.0, 1]])
    step(19, 330, [[1.0, 2.0, 2], [3.8, 2.0, 2]], dict(event, tick=329))
    result = tracker.summary()
    assert result["samples"] == 3 and result["closed"]
    assert result["after"]["0"]["ticks_since"] == 2
    assert result["after"]["10"]["companions"] == 1
    assert result["after"]["30"] is None
    assert result["min_wall_gap"] == 0
    assert result["max_horizontal_change"] == pytest.approx(1 / 3)
    # Never continue following an arbitrary top after the first two coexist.
    step(38, 700, [[2.0, 2.0, 2]])
    assert tracker.summary() == result
    tracker = FirstTop(p, [10])
    with pytest.raises(ValueError, match="lost"):
        step(8, 12, [], event)
