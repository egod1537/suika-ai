from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiment_runtime.studies import matrix, resolve
from planning.auxiliary import binary_summary
from planning.policy import ActorCritic, pack, tensor_inputs
from planning.ppo import update
from planning.rollout import Worlds, collect
from planning.study_eval import play
from planning.study_policy import policy_for


def setup(name, count=2):
    study = resolve(matrix(), name, "smoke")
    spec = policy_for(study)
    return Worlds(count, 2, 41, spec=spec, study=study), ActorCritic(spec), study


def test_waits_are_decisions_and_deadline_is_a_truncation():
    w, net, study = setup("t01")
    study["env"]["max_decisions"] = 4
    hashes = w.env.state_hashes()
    with pytest.raises(ValueError):
        w.advance(np.array([0, 512]))
    assert w.env.state_hashes() == hashes
    w.advance(np.array([0, 511]))
    w.advance(np.array([516, 512]))
    w.advance(np.array([514, 101]))
    state = w.state()
    assert state["intervals"]["waits"] == [2, 0]
    assert state["intervals"]["drops"] == [1, 2]
    other = Worlds(2, 1, 41, state, spec=net.spec, study=study)
    assert state == other.state()
    with pytest.raises(ValueError):
        other.advance(np.array([513, 12]))
    for worlds in (w, other):
        _, term, trunc, valid, info, _ = worlds.advance(np.array([511, 513]))
        assert not term.any() and trunc.all() and valid.all()
        assert [d["turn"] for d in info] == [2, 2] and not info[0]["final_observation"][
            "action_mask"
        ].any()
        assert (
            info[0]["final_observation"]["object_mask"].any()
            and not worlds.obs["object_mask"].any()
        )
    assert w.state() == other.state()


@pytest.mark.parametrize(
    "name",
    [
        "a00",
        "t01",
        "a03",
        "a04",
        "a00p",
        "a01s",
        "a02s",
        "a03s",
        "a04s",
        "s02",
        "h03",
        "r02",
        "f02",
        "f03",
    ],
)
def test_study_rollout_update_on_cpu(name):
    torch.manual_seed(71)
    w, net, study = setup(name)
    study["env"]["max_decisions"] = 5
    study["model"]["survival_h"] = 2
    cfg = study["ppo"] | dict(
        update_epochs=1,
        minibatch=8,
        entropy_coef=0.01,
        observable=True,
        study=study,
        cache_spatial=study["model"]["cache_spatial"],
    )
    batch = collect(w, net, 8, 1, cfg)
    assert np.all(batch.raw["policy_version"] == 1) and len(batch.finals) == 2
    assert batch.raw["truncated"][4].all() and (batch.raw["duration"] > 0).all()
    assert batch.raw["is_drop"].sum() == batch.metrics["drops"]
    if name == "t01":
        np.testing.assert_allclose(
            batch.raw["duration"], batch.raw["ticks"] / study["ppo"]["reference_ticks"]
        )
        assert batch.inputs["action_mask"].shape == (16, 517)
        assert not batch.inputs["action_mask"][:2, -5:].any()
    if name in ("f02", "f03"):
        assert batch.inputs["motion_valid"][..., 0].any()
        assert bool(batch.inputs["motion_valid"][..., 3:].any()) == (name == "f03")
    if name == "a00":
        np.testing.assert_array_equal(batch.raw["reward"], batch.raw["raw_score"])
    if name == "r02":
        assert np.abs(batch.raw["potential"]).sum() > 0
    params = list(net.parameters())
    before = [x.detach().clone() for x in params]
    train = SimpleNamespace(device="cpu", cfg=cfg, model=net, step=0)
    train.opt = torch.optim.AdamW(params, lr=0.0003)
    train.schedule = torch.optim.lr_scheduler.LambdaLR(train.opt, lambda _: 1)
    actual = update(train, batch, 1)
    assert any(not torch.equal(a, b) for a, b in zip(params, before, strict=True))
    assert actual["updates"] == 2 and actual["loss"] == pytest.approx(actual["loss"])
    if name == "h03":
        assert (
            actual["aux_grad"] > 0
            and actual["survival_n"] > 0
            and actual["cycle_n"] == 0
        )
    with pytest.raises(ValueError):
        update(train, batch, 2)


def test_shortened_horizon_keeps_all_failures_and_bootstrap():
    w, net, study = setup("w04", 4)
    study["env"]["max_decisions"] = 12
    b = collect(
        w, net, 128, 0, study["ppo"] | dict(observable=True, cache_spatial=True)
    )
    assert b.raw["reward"].shape == (64, 4)
    assert len(b.finals) == 20 and b.metrics["truncated"] == 20
    assert b.queries.shape[:2] == (256, 512)
    # A final budget of 64 cannot shrink to 32 just because a game ended.
    tail = collect(
        w, net, 64, 1, study["ppo"] | dict(observable=True, cache_spatial=True)
    )
    assert tail.raw["reward"].shape == (64, 4)
    assert (b.raw["episode_id"][-1] >= 20).all()
    assert b.samples["target"].isfinite().all()


def test_never_bootstrap_from_reset_observation():
    w, net, s = setup("a00")
    s["env"]["max_decisions"] = 1
    batch = collect(w, net, 1, 0, s["ppo"] | dict(observable=True))
    with torch.no_grad():
        inputs = {
            k: np.stack([batch.finals[(0, i)][k] for i in range(2)]) for k in w.obs
        }
        _, last = net(tensor_inputs(pack(inputs, observable=True)))
        target = (
            torch.tensor(batch.raw["reward"][0]) / s["ppo"]["reward_scale"]
            + s["ppo"]["gamma"] * last
        )
    torch.testing.assert_close(target, batch.samples["target"])


def test_wait_limit_rechecked_in_greedy_eval():
    import time

    w, net, s = setup("t01")
    from planning.evaluation import actor_copy

    with torch.no_grad():
        net.wait.bias.fill_(100)
    s["env"]["decision_limit_eval"] = 8
    row = play((s, 0, "fixture", time.monotonic() + 20), actor=actor_copy(net))
    assert row["termination_reason"] == "decision_limit"
    assert row["decisions"] == 8 and row["drops"] == 3 and len(row["waits"]) == 5
    assert row["actions"][0] < 512 and row["illegal"] == 0


def test_calibration_ties_and_missing_success():
    a = binary_summary(np.array([0.9, 0.2, 0.1, 0.9]), np.array([1.0, 0.0, 0.0, 1.0]))
    assert a["auroc"] == a["average_precision"] == 1.0
    assert binary_summary(np.array([0.5, 0.5]), np.array([1.0, 0.0]))["auroc"] == 0.5
    assert binary_summary(np.array([0.2]), np.array([0.0]))["auroc"] is None


def test_snapshot_training_excludes_past_points_and_restores_exactly(tmp_path):
    from dataclasses import asdict

    from merge_sim import Simulator

    from experiment_runtime.contracts import digest_obj
    from experiment_runtime.studies import CLASSIC
    from perception.data.schemas import write_json

    source = tmp_path / "games.json"
    m = matrix()
    study = resolve(m, "c01", "smoke")
    study["model"].update(mixture=[0, 1, 0], mid_turns=[5, 10])
    study["ppo"]["envs"] = 2
    spec = policy_for(study)
    env = Simulator(CLASSIC)
    env.reset(8901)
    actions = []
    for i in range(1000):
        actions.append(245)
        _, _, term, trunc, d = env.step_classic_interval(drop_bin=245, hold_ticks=16)
        if term or trunc:
            break
    assert term and not trunc
    r = dict(seed=8901, actions=actions, score=d["score"])
    item = dict(
        format="ppo-training-games-v1",
        source="on-policy",
        action_mode="sample",
        job="training",
        games=dict(peak=r | dict(sha256=digest_obj(r))),
        identity=dict(seed=41, spec=asdict(spec)),
    )
    write_json(source, item)
    w = Worlds(2, 1, 41, spec=spec, study=study, starts=source)
    assert min(w.accounting.drops) >= 5
    score = w.scores.copy()
    rewards, _, _, _, info, _ = w.advance(np.array([22, 342]))
    assert [
        row["score"] - old for row, old in zip(info, score, strict=True)
    ] == rewards.tolist()
    state = w.state()
    other = Worlds(2, 2, 41, state, spec=spec, study=study, starts=source)
    assert other.state() == state
    write_json(source, item | dict(source="test_locked"))
    with pytest.raises(ValueError):
        Worlds(2, 1, 41, spec=spec, study=study, starts=source)


def test_motion_state_resume_and_policy_boundary():
    from planning.study_rollout import oracle_motion

    w, net, study = setup("f03")
    for _ in range(10):
        w.advance(np.array([1, 415]))
    restored = Worlds(2, 2, 41, w.state(), spec=net.spec, study=study)
    x = w.accounting.inputs(pack(w.obs, observable=True), net.spec)
    y = restored.accounting.inputs(pack(restored.obs, observable=True), net.spec)
    assert x.keys() == y.keys() and not {
        "entity_id",
        "seed",
        "training_motion",
    }.intersection(x)
    for key in x:
        np.testing.assert_array_equal(x[key], y[key])
    assert x["motion_valid"].sum() > 0
    with pytest.raises(ValueError):
        oracle_motion([[], []], x["object_mask"])
    study["env"]["decision_limit_eval"] = 4
    import time

    from planning.evaluation import actor_copy

    row = play((study, 0, "test", time.monotonic() + 5), actor=actor_copy(net))
    assert row["termination_reason"] == "decision_limit" and row["illegal"] == 0
