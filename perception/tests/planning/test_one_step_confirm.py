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


def test_complete_replay_and_no_promotion_of_censored_games(monkeypatch):
    pytest.importorskip("merge_sim")
    from planning.spatial import one_step_confirm_report as report

    monkeypatch.setattr(oc, "LIMIT", 4)
    monkeypatch.setattr(report, "N", 2)
    cfg = {"seed_domain": "truncated-smoke-only", "games": 2}
    env, p = oc.new_world()
    rows = []
    for i in range(2):
        seed = oc.seed_for(cfg["seed_domain"], i)
        trial = oc.play("test", i, seed, "older-panel")
        rows.extend(report.observe(env, p, trial))
    data = report.report(rows, cfg)
    assert not data["gates"]["all_terminal"]
    assert not data["meets_score_rule"]
    assert data["primary"]["n_games"] == 2
    assert all(r["calls"] == 4 * 16 for r in rows)
    assert all(r["censored"] == 1 for r in rows)
    with pytest.raises(ValueError):
        report.report(rows[:-1], cfg)
    rows[1]["calls"] += 1
    with pytest.raises(ValueError):
        report.report(rows, cfg)


def test_counterfactual_counts_at_same_and_lower_immediate_gain():
    from planning.spatial.one_step_confirm_report import decisions

    first = node()
    second = node()
    second["tail"][2] = 0
    for item in (first, second):
        item.update(choices=oc.choices(item), ticks=1600, elapsed=0.1)
    v = decisions([0, 1], [first, second])
    assert (v["one1_changes"], v["ties_reordered"]) == (2, 2)
    assert (v["one1_lower_gain"], v["foregone_immediate_points"]) == (1, 1)
    assert v["one1_changed_at_same_gain"] == 1


def test_all_64_natural_starts_and_source_seed_order():
    import csv
    import json
    from pathlib import Path

    from experiment_runtime.contracts import digest_obj
    from perception.data.schemas import digest
    from planning.spatial.one_step_confirm_report import report

    folder = Path(__file__).resolve().parents[3] / "docs/research/v01"
    dest = folder / "one-step-confirm.csv"
    data = json.loads(dest.with_suffix(".json").read_bytes())
    cfg = oc.read(oc.PLAN)
    assert digest(dest) == data["rows_sha256"]
    assert digest_obj(cfg) == data["plan"]
    assert cfg["reference_rows_sha256"] == digest(folder / "one-step-games.csv")
    with dest.open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == data["replayed"] == 3 * 64
    assert data["logical_calls"] == sum(int(r["drops"]) * 16 for r in rows)
    assert 0 < data["physical_calls"] <= data["logical_calls"]
    expected = report(rows, cfg)
    assert expected == {k: data[k] for k in expected}
    assert expected["primary"]["n_games"] == 64
    assert expected["primary"]["draws"] == 10000
