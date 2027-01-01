"""Small synthetic treatment audits. Never included in research measurements."""

from copy import deepcopy

import pytest

from experiment_runtime.contracts import digest_obj
from planning.long_horizon import freeze, panels
from planning.long_horizon.panel_data import policy_tag, score_at_tick
from planning.long_horizon.protocol import panel


def segment(seed, arm, previous=None):
    p = freeze.PROTOCOL
    stage = 3 if previous is None else 4
    end = p["stage_epochs"][stage - 1]
    initial = arm in ("a", "b")
    model = digest_obj([seed, initial])
    job = digest_obj([arm, stage, seed])[:16]
    name = freeze.VARIANTS.get(arm, arm)
    params = dict(
        arm=name,
        feature_mode="none",
        config={"potential_scale": p["potential_scale"]},
        reward_mode="score" if name == "b1" else "potential",
    )
    fork = dict(
        mode="scratch",
        pretrain=None,
        rollout_reused=False,
        actor_hash=model,
        model_hash=model,
    )
    if previous:
        fork.update(mode="resume", previous=freeze.continuation(previous))
    elif initial:
        parent = p["parent_by_train_seed"][str(seed)]
        fork.update(
            mode="actor",
            parent=freeze.SOURCES[str(parent)],
            critic_reset=True,
            optimizer_reset=True,
            optimizer_slots=0,
            pretrain=dict(seed=parent, decisions=p["s0_decisions"]),
        )
    artifacts = {
        k: dict(id="a" + digest_obj([k, job])[:20], sha256=digest_obj([k, job]))
        for k in ("actor", "checkpoint-index", "latest")
    }
    return dict(
        receipt=dict(job=job, artifacts=artifacts),
        meta=dict(
            schema="v1",
            env="fixed",
            env_profile="default",
            trainer="ppo",
            fixed_panel=panel(p, "val"),
            action_space=512,
            physics_hz=50,
            lookahead=0,
            train_seed=seed,
            job_id=job,
            strategy=params,
            design=dict(arm=arm, stage=stage),
            initialization=fork,
            checkpoint_index_hash=artifacts["checkpoint-index"]["sha256"],
        ),
        games={0: [model]},
        initial_actions=model,
        rows=[
            dict(epoch=0, valid=True, sha256=digest_obj(["zero", job])),
            dict(epoch=end, sha256=artifacts["latest"]["sha256"], valid=True),
        ],
    )


def cohort():
    return [
        segment(seed, k)
        for seed in freeze.ANALYSIS["long"]["train_seeds"]
        for k in freeze.CORE
    ]


def test_s0_reference_selection_and_test_freeze(tmp_path):
    rows = cohort()
    core = freeze.validate_layout(rows)
    plan = freeze.build_plan(core, "stage", note="fixture")
    assert len(plan["models"]) == 6
    assert {q["replicate"] for q in plan["models"]} == {2, 3}
    assert all(q["arm"] == "a" and q["epoch"] == 0 for q in plan["models"])
    assert len(freeze.build_plan(core, "extend")) == 12
    with pytest.raises(ValueError, match="incomplete"):
        freeze.build_plan(core, "test", note="fixture")
    all_rows = rows + [segment(s, arm, prev) for (_, arm, s), prev in core.items()]
    full = freeze.validate_layout(all_rows)
    lock = freeze.build_plan(full, "test", note="fixture")
    assert len(lock["models"]) == 27
    assert len(set(q["name"] for q in lock["models"])) == 27
    out = tmp_path / "test.json"
    freeze.frozen_write(out, lock)
    freeze.frozen_write(out, lock)
    with pytest.raises(ValueError, match="differs"):
        freeze.frozen_write(out, dict(lock, selection="other"))
    changed = deepcopy(all_rows)
    changed[-1]["meta"]["initialization"]["previous"]["id"] = "different"
    with pytest.raises(ValueError, match="P3 checkpoint"):
        freeze.validate_layout(changed)


def test_incomparable_sources_fail_closed():
    a, b, c, d = cohort()[:4]
    with pytest.raises(ValueError, match="reference"):
        freeze.validate_layout([b])
    with pytest.raises(ValueError, match="duplicate"):
        freeze.validate_layout([a, a])
    with pytest.raises(ValueError, match="actions"):
        freeze.validate_layout([c, dict(d, initial_actions="other")])
    invalid = deepcopy(b)
    invalid["meta"]["initialization"]["parent"] = {}
    with pytest.raises(ValueError, match="warm-start"):
        freeze.validate_layout([a, invalid])
    invalid = deepcopy(b)
    invalid["meta"]["strategy"]["feature_mode"] = "additional"
    with pytest.raises(ValueError, match="treatment"):
        freeze.validate_layout([a, invalid])
    x = freeze.pin(a)
    with pytest.raises(ValueError, match="duplicate"):
        freeze.lock("test", [x, dict(x, name="copy")], "fixture")


def test_spatial_weights_do_not_duplicate_primary_groups():
    seeds = freeze.ANALYSIS["spatial"]["seed_order"]
    core = {k: {s: [] for s in seeds[:3]} for k in ("a3", "b3", "c3", "d3", "s0")}
    extra = {policy_tag(k, 3): {s: [] for s in seeds[3:]} for k in ("b1", "b7")}
    extra[policy_tag("b4", 3)] = {s: ["ladder"] for s in seeds}
    extra[policy_tag("b6", 3)] = {s: [] for s in seeds[:3]}
    core[policy_tag("b", 4)] = {s: ["warm"] for s in seeds[:3]}
    selected = {k: b for k, a, b in panels.comparisons(core | extra)}
    assert selected["b4-b3"][seeds[0]] == ["warm"]
    assert selected["b4-b1-3"][seeds[0]] == ["ladder"]
    pairs = {name: sorted(a) for name, a, b in panels.comparisons(core | extra)}
    assert pairs["b4-b1-5"] == pairs["b7-b1-5"] == seeds
    assert pairs["b6-b1-3"] == seeds[:3] and "b6-b1-5" not in pairs
    extra[policy_tag("b7", 3)][seeds[0]] = []
    with pytest.raises(ValueError, match="duplicate"):
        list(panels.comparisons(core | extra))


def test_exact_shift_quantiles_and_physics_boundaries():
    a = {s: [dict(seed=i, score=s * i) for i in range(8)] for s in (1, 2, 3)}
    b = {
        s: [dict(r, score=r["score"] + 20) for r in rows[::-1]] for s, rows in a.items()
    }
    q = panels.quantile_differences(a, b, 512)
    assert all(
        r["delta"] == pytest.approx(20) and r["ci"] == pytest.approx([20, 20])
        for r in q.values()
    )
    c = dict(b)
    del c[2]
    with pytest.raises(ValueError, match="unmatched"):
        panels.quantile_differences(a, c, 256)
    tr = dict(ticks=[61, 39, 18], scores=[0, 3, 9])
    assert score_at_tick(tr, 99, False) == 0
    assert score_at_tick(tr, 100, False) == 3
    assert score_at_tick(tr, 118, False) == 9
    assert score_at_tick(tr, 119, False) is None
    assert score_at_tick(tr, 119, True) == 9


def test_unequal_lengths_carry_scores_after_death_only():
    x = dict(seed=1, terminal=True, drops=3, scores=[2, 4, 6], score=6)
    y = dict(seed=1, terminal=True, drops=4, scores=[3, 5, 8, 10], score=10)
    out = panels.common_last({1: [x]}, {1: [y]})
    assert out["common"]["delta"] == 1
    assert out["tail"]["delta"] == 3
    assert panels.common_last({1: [x]}, {1: [dict(y, terminal=False)]}) is None
