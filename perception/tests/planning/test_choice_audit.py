"""Static geometry before each action, observed results only after the decision."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from experiment_runtime.profiles import RECIPES, input_kinds
from experiment_runtime.studies import CLASSIC, matrix, resolve
from planning.choice_audit import ChoiceAudit, choice
from planning.strategy_audit import replay


def setup_board():
    p = SimpleNamespace(
        S=2, K=3, actions=41, height=8.0, width=4.0, radii=(0.2, 0.3, 0.5)
    )
    return p, np.linspace(0.0, 4.0, p.actions), np.ones(p.actions, dtype=bool)


def test_width_uses_physical_units_and_no_hidden_order():
    p, x, m = setup_board()
    board = np.asarray([[1.0, 0.3, 0], [3.0, 0.4, 1]])

    def get(a, b=board):
        return choice(b, p, 0, 1, m, x, a, 0.15)

    k, y = get(10)
    assert k == "direct_wide" and y["robust_available"] == y["same_available"] == 1
    assert y["clear_next"] == 1 and y["touched_next"] == 0
    assert get(13)[0] == "direct_edge" and get(20)[0] == "passed"
    assert get(30)[1]["touched_next"] == 1
    assert get(10, board[::-1]) == (k, y)
    mirror = board.copy()
    mirror[:, 0] = 4.0 - mirror[:, 0]
    assert get(30, mirror) == (k, y)
    assert get(10, [[1.0, 0.2, 0], [1.0, 1.0, 2]])[0] == "covered"
    assert get(10, [board[1]])[0] == "absent" and get(10, [])[0] == "empty"
    m[10] = False
    with pytest.raises(ValueError):
        get(10)
    m[6:15] = False
    assert not get(20)[1]["same_available"]


def test_tied_obstacle_and_edge_use_only_legal_positions():
    p, x, m = setup_board()
    assert choice([[0, 0.4, 0]], p, 0, 0, m, x, 0, 0.15)[0] == "direct_wide"
    tied = [[1.0, 0.4, 0], [1.0, 0.3, 1]]
    for board in (tied, tied[::-1]):
        assert choice(board, p, 0, 1, m, x, 10, 0.15)[0] == "direct_edge"
    for b in ([[1, 1, -1]], [[1, 1, 1.5]], [[np.nan, 1, 2]]):
        with pytest.raises(ValueError):
            choice(b, p, 0, 1, m, x, 10, 0.15)


def test_outcomes_follow_observations_exactly_once():
    p, x, m = setup_board()
    row = {
        "global": np.array([1, 0, 0, 1]),
        "objects": np.zeros((1, 7)),
        "object_mask": np.zeros(1, bool),
        "action_mask": m,
    }
    audit = ChoiceAudit(SimpleNamespace(action_position=x.__getitem__), p, 0.15)
    with pytest.raises(ValueError):
        audit.outcome({}, 0, False)
    with pytest.raises(ValueError):
        audit.observe(row | {"global": np.zeros(4)}, 10)
    audit.observe(row, 10)
    with pytest.raises(ValueError):
        audit.observe(row, 10)
    audit.outcome({"merge_events": []}, 0, False)
    row["objects"][0, 4] = 1
    row["objects"][0, 0] = 0.25
    row["objects"][0, 1] = 0.05
    row["object_mask"][:] = True
    audit.observe(row, 10)
    audit.outcome({"merge_events": [{"input_type": 0}, {"input_type": 1}]}, 4, True)
    summary = audit.summary(2, 4)
    assert summary["direct_wide"]["chain"] == summary["direct_wide"]["same_step"] == 1
    assert summary["empty"]["same_step"] == 0
    with pytest.raises(ValueError):
        audit.summary(2, 3)


def test_only_validation_and_fixed_drops():
    m = matrix()
    assert input_kinds(RECIPES["nm-audit-choices"]) == {"dataset": "scores"}
    for radius in (-1, 0, True, 0.7, None, float("nan")):
        m["measurements"]["audit-choices"]["choice_radius"] = radius
        with pytest.raises(ValueError, match="choice diagnostic"):
            resolve(m, "audit-choices", "benchmark")
    for k in ("audit-wait", "audit-late"):
        m["measurements"][k]["choice_radius"] = 0.1
        with pytest.raises(ValueError, match="choice diagnostic"):
            resolve(m, k, "benchmark")


def test_same_sealed_scores_with_and_without_decision_accounting(monkeypatch):
    Simulator = pytest.importorskip("merge_sim").Simulator
    from planning import study_eval

    short = resolve(matrix(), "audit-fixed", "benchmark")
    short["env"]["decision_limit_eval"] = 24
    actor = SimpleNamespace(spec=SimpleNamespace())
    monkeypatch.setattr(study_eval, "decision", lambda *a, **k: [128])
    row = study_eval.play((short, 2, "check", time.monotonic() + 30), actor=actor)

    def inspect(study):
        return replay(row, study, Simulator(CLASSIC), lambda: False)

    normal = inspect(short)
    measured = inspect(resolve(matrix(), "audit-choices", "benchmark"))
    groups = measured.pop("choices")
    assert normal == measured
    assert sum(g["n"] for g in groups.values()) == row["drops"]
    assert sum(g["score"] for g in groups.values()) == row["score"]
