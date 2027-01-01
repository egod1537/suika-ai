"""The replication only uses archived or synthetic starts in preflight checks."""

from copy import deepcopy

import pytest

from planning.spatial import one_step_confirm as oc


def node():
    return {
        "actions": list(range(16)),
        "raw": [2, 2, 1, 32] + [0] * 12,
        "end": [False, False, False, True] + [False] * 12,
        "tail": [0.0, 0.03, 0.7, 1.0] + [0.0] * 12,
        "start": 0.5,
    }


def test_stable_score_and_spatial_decisions_with_survival_first():
    q = node()
    assert oc.choices(q) == {"one0": 0, "tie": 1, "one1": 2}
    q["tail"][2] = 0.0
    assert oc.choices(q) == {"one0": 0, "tie": 1, "one1": 1}
    q["tail"][1] = 0.0
    assert oc.choices(q) == dict.fromkeys(oc.ARMS, 0)
    q["end"] = [True] * 16
    assert oc.choices(q) == dict.fromkeys(oc.ARMS, 3)
    q["actions"][3] = 2
    with pytest.raises(ValueError):
        oc.choices(q)


def test_original_planner_and_shared_node_estimates_match():
    pytest.importorskip("merge_sim")
    from planning.spatial.one_step_games import decide

    env, p = oc.new_world()
    branch, _ = oc.new_world()
    env.reset(609)
    for bin_id in (38, 500, 140, 11, 47):
        oc.step(env, bin_id)
    h = env.state_hash()
    q = oc.probe(env, branch, p, 718)
    for enabled, key in ((False, "one0"), (True, "one1")):
        v = decide(env, p, 718, enabled)
        j = q["choices"][key]
        assert v["action"] == q["actions"][j]
        assert v["first_raw"] == q["raw"][j]
        assert v["terminal"] == q["end"][j]
        assert v["ticks"] == q["ticks"]
    assert h == env.state_hash()


def test_common_prefix_and_each_played_action_are_checked(monkeypatch):
    pytest.importorskip("merge_sim")
    monkeypatch.setattr(oc, "LIMIT", 4)
    args = ("preflight", 4, 609, "older-panel")
    q = oc.play(*args)
    oc.validate(q, *args)
    assert q["nodes"][0]["token"] == q["arms"]["tie"]["tokens"][0]
    assert all(r["censored"] and r["path"][0] == 0 for r in q["arms"].values())
    for field in ("path", "actions", "scores", "tokens"):
        bad = deepcopy(q)
        bad["arms"]["one0"][field][0] += 1
        with pytest.raises(ValueError):
            oc.validate(bad, *args)
    q["nodes"][0]["choices"]["tie"] += 1
    with pytest.raises(ValueError):
        oc.validate(q, *args)
