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
