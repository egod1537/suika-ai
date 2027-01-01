import time

import numpy as np
import pytest

from experiment_runtime.profiles import RECIPES, input_kinds
from experiment_runtime.studies import matrix, resolve
from planning.teacher_data import training_observation


def test_teacher_uses_disjoint_episodes_and_strips_unavailable_fields():
    from planning.state import seed_for

    study = resolve(matrix(), "teacher", "benchmark")
    assert study["experiment"]["split"] == "teacher"
    assert input_kinds(RECIPES["nm-i01-confirm"]) == {"checkpoint": "search-model"}
    assert input_kinds(RECIPES["nm-bc"]) == {"dataset": "search-dataset"}
    assert RECIPES["nm-bc"]["options"]["value_coef"] == 0

    def seeds(split):
        return {
            seed_for("nm-game", split, study["seeds"][split], i) for i in range(100)
        }

    assert not (
        seeds("teacher") & (seeds("val") | seeds("stress") | seeds("test_locked"))
    )
    ob = dict(
        objects=np.ones((2, 4)),
        object_mask=np.ones(2, dtype=bool),
        action_mask=np.ones(512, dtype=bool),
        danger_timer=123.0,
    )
    ob.update({"global": np.ones(13), "queue": "unavailable"})
    visible = training_observation(ob)
    assert "queue" not in visible and not visible["danger_timer"]
    assert not visible["global"][[-3, -1]].any() and ob["global"].all()
    ob["action_mask"][1] = False
    with pytest.raises(ValueError):
        training_observation(ob)
    m = matrix()
    m["measurements"]["teacher"]["split"] = "val"
    with pytest.raises(ValueError, match="exclusive"):
        resolve(m, "teacher", "benchmark")


def test_teacher_observations_and_censored_returns(tmp_path):
    pytest.importorskip("merge_sim")
    from planning.study_eval import play

    study = resolve(matrix(), "teacher-check", "benchmark")
    study["env"]["decision_limit_eval"] = 3
    study["search"]["simulations"] = 3
    (tmp_path / "shards").mkdir()
    row = play((study, 0, "teacher", time.monotonic() + 15, tmp_path))
    assert row["split"] == "teacher" and row["shard"]["split"] == "train"
    assert row["termination_reason"] == "decision_limit" and row["decisions"] == 3
    with np.load(tmp_path / row["shard"]["path"], allow_pickle=False) as d:
        assert not d["return_valid"].any()
        assert not d["danger_timer"].any() and not d["global"][:, [-1, -3]].any()
        assert (d["visits"].sum(1) == 3).all() and d["action_mask"].all()
        assert d["pi"].shape == (3, 512)
        np.testing.assert_allclose(d["pi"].sum(1), 1, atol=1e-6)
        np.testing.assert_array_equal(d["selected"], row["actions"])
    with pytest.raises(ValueError, match="teacher path"):
        play((study, 0, "teacher", time.monotonic() + 1))
