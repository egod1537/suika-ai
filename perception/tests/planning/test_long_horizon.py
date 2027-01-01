"""Labeled synthetic tests for the detector and small, real CPU PPO resume checks."""

import json
import time
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiment_runtime.contracts import Selection
from experiment_runtime.profiles import RECIPES, plan
from experiment_runtime.strategy_budget import budget
from perception.data.schemas import digest
from perception.training.checkpoint import load_run
from planning.long_horizon.checkpoint_fork import fork_weights, model_hash
from planning.long_horizon.detect import Point, confirm, detect, gate
from planning.long_horizon.ledger import preserve, protected
from planning.long_horizon.protocol import checkpoints, panel, read_protocol, validate
from planning.long_horizon.statistics import (
    clustered_spearman,
    describe,
    paired_games,
    survival,
)
from planning.policy import ActorCritic
from planning.ppo import train
from planning.study_policy import policy_for

P = read_protocol()


def models():
    spec = policy_for(RECIPES["nm-a00-long"]["options"]["study"])
    model = ActorCritic(spec)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5)
    return SimpleNamespace(model=model, opt=opt, schedule=schedule)


def test_t01_t03_paired_initial_actor_and_reset_control():
    torch.set_num_threads(1)
    t = models()
    sum(a.square().sum() for a in t.model.parameters()).backward()
    t.opt.step()
    state = dict(model=deepcopy(t.model.state_dict()), optimizer=t.opt.state_dict())
    s0 = model_hash(t.model, actor=False)
    hashes = []
    for arm in ("a", "b"):
        assert (
            RECIPES[f"nm-lh-{arm}-41"]["options"]["study"]["design"]["initialization"]
            == "actor"
        )
        torch.manual_seed(750)
        q = models()
        manifest = fork_weights(q, state, "actor")
        assert manifest["source_model_hash"] == s0 != manifest["model_hash"]
        assert model_hash(q.model) == model_hash(t.model)
        assert (
            manifest["critic_reset"]
            and not q.opt.state
            and not manifest["rollout_reused"]
        )
        hashes.append(model_hash(q.model, actor=False))
    assert hashes[0] == hashes[1]
    full = models()
    m = fork_weights(full, state, "full")
    assert not m["critic_reset"] and full.opt.state
    assert model_hash(full.model, actor=False) == s0 == model_hash(t.model, actor=False)
    assert full.opt.param_groups[0]["lr"] == full.schedule.get_last_lr()[0]


class CpuTrial:
    """Exercise the trainer without any MPS or operator credentials."""

    def __init__(self, root, variant="b7"):
        key = f"nm-spatial-{variant}-pilot"
        self.path = root
        root.mkdir()
        self.iteration = 1
        self.resume = None
        self.options = deepcopy(RECIPES[key]["options"])
        self.started = time.monotonic()
        req = plan(
            Selection(config_id=key, idempotency_key="trial"), "cli", "a" * 40, "jtrial"
        )
        self.req = req.model_copy(
            update={"limits": req.limits.model_copy(update={"max_steps": 2})}
        )
        self.options.update(device="cpu", horizon=8, updates=1, minibatch=128)
        s = self.options["study"]
        s["experiment"].update(budget=256, rollouts=2, val_games=2)
        s["design"].update(end_epoch=2, checkpoints=[0, 1, 2], schedule_decisions=256)
        p = s["design"]["protocol"]
        p["panel_games"]["val"] = 2
        p["decision_batch"] = 128
        self.pause = False

    def progress(self, *args, **kwargs):
        pass

    def stopping(self):
        return (
            self.pause and hasattr(self, "saved") and self.saved["data"]["epoch"] >= 1
        )

    def checkpoint(self, kind, receipt):
        self.saved = dict(stage=kind, data=receipt)

    def output(self, kind, filename):
        assert (self.path / filename).is_file()


def test_t02_t04_t05_t13_exact_ppo_resume_and_final_selection(tmp_path):
    a = CpuTrial(tmp_path / "a")
    b = CpuTrial(tmp_path / "b")
    first = train(a)
    b.pause = True
    with pytest.raises(InterruptedError):
        train(b)
    assert b.saved["data"]["step"] == 1
    b.resume = b.saved
    b.iteration += 1
    b.pause = False
    second = train(b)
    assert first["decisions"] == second["decisions"] == 256
    assert second["training_reward"] != second["raw_reward"] / 48
    x, y = [load_run(c.path / "latest.pt") for c in (a, b)]
    assert all(torch.equal(x["model"][k], v) for k, v in y["model"].items())
    assert x["extra"]["worlds"]["hashes"] == y["extra"]["worlds"]["hashes"]
    assert x["scheduler"] == y["scheduler"] and x["step"] == y["step"] == 2
    assert torch.equal(x["rng"]["torch"], y["rng"]["torch"])
    assert (
        first["final_validation"]["mean_score"]
        == second["final_validation"]["mean_score"]
    )
    saved = json.loads((b.path / "checkpoint_index.json").read_bytes())
    assert [q["added_decisions"] for q in saved["checkpoints"]] == [0, 128, 256]
    assert saved["checkpoints"][0]["validation"]
    assert (b.path / "checkpoints.parquet").read_bytes()[:4] == b"PAR1"
    assert all(
        r["model_version"] == "jtrial-2"
        for r in json.loads((b.path / "scores.json").read_bytes())
    )
    b.resume = None
    with pytest.raises(ValueError, match="nonempty|duplicate"):
        train(b)


def test_t06_panels_budgets_and_pins():
    groups = [panel(P, name) for name in P["panel_seed"]] + [
        panel(P, "confirmation", replicate=1)
    ]
    merged = [s for g in groups for s in g]
    assert len(set(merged)) == len(merged)
    assert not set(P["spatial_train"]) & set(merged)
    with pytest.raises(ValueError):
        panel(P, "test", replicate=1)
    with pytest.raises(ValueError):
        panel(P, "confirmation", replicate=2)
    with pytest.raises(ValueError):
        plan(
            Selection(
                config_id="nm-lh-a-41", idempotency_key="wrong", checkpoint_id="other"
            ),
            "cli",
            "c" * 40,
            "jcase",
        )
    with pytest.raises(ValueError):
        validate(P | {"auto_extend": True})
    with pytest.raises(ValueError):
        validate(P | {"max_total_gpu_hours": "pending"})
    epochs = checkpoints(P, 976)
    assert (
        set(P["stage_epochs"]) <= set(epochs) and max(np.diff(epochs)) * 2048 <= 50000
    )
    for profile in ("nm-lh-a-41", "nm-lh-b-41", "nm-lh-c", "nm-lh-d"):
        q = RECIPES[profile]["options"]["study"]
        assert q["design"]["checkpoints"] == checkpoints(P, 488)
        assert q["env"]["max_drops"] == 200000
        assert q["model"]["strategy"] == "S0"
        assert len(q["design"]["s0_reproduction"]) == 3
    a = RECIPES["nm-lh-b-41"]["options"]["study"]
    b = RECIPES["nm-lh-c"]["options"]["study"]
    assert a["spatial"] == b["spatial"] and a["ppo"] == b["ppo"]


def series(values, *, caps=None):
    return [
        Point(
            "synthetic",
            i + 1,
            49000 * (i + 1),
            tuple(range(20)),
            caps[i] if caps else "same",
            tuple(np.linspace(z - 5, z + 5, 20)),
            (0,) * 20,
        )
        for i, z in enumerate(values)
    ]


def fixtures(score):
    return [
        dict(
            seed=i,
            score=score + i % 5,
            termination_reason="gameover",
            ticks=300,
            drops=40,
            number_removed=0,
            watermelon=False,
            illegal=0,
        )
        for i in range(100)
    ]


def test_t07_flat_noise_and_transient():
    for series_scores in (
        [100] * 12,
        [102, 99, 100, 104, 98, 101, 99, 102, 98, 104, 105, 100],
    ):
        assert not any(
            e["status"] in ("candidate", "needs_fresh")
            for e in detect(series(series_scores), P)
        )
    report = detect(series([100] * 6 + [130, 100, 98]), P)
    assert [e for e in report if e["status"] == "rejected" and e["persistence"] == 1]


def test_t08_three_then_independent_confirmation():
    samples = series([100] * 5 + [130] * 3)
    event = detect(samples[:6], P)[-1]
    assert event["status"] == "candidate" and event["persistence"] == 1
    with pytest.raises(ValueError):
        confirm(event, fixtures(100), fixtures(130), P, ordinal=0)
    event = detect(samples, P)[-1]
    assert event["persistence"] == 3 and event["status"] == "needs_fresh"
    assert (
        confirm(event, fixtures(100), fixtures(130), P, ordinal=0)["status"]
        == "confirmed"
    )
    assert (
        confirm(event, fixtures(100), fixtures(90), P, ordinal=1)["status"]
        == "rejected"
    )
    with pytest.raises(ValueError):
        confirm(event, fixtures(100), fixtures(120), P, ordinal=1, used=[14])
    assert gate(P, samples, [], events=[event]) == "breakthrough_candidate"


def test_t09_t10_gradual_protocol_change_gap_irregular():
    scores = [100] * 5 + list(range(101, 131))
    report = detect(series(scores), P)
    assert "needs_fresh" not in [r["status"] for r in report]
    # Uneven decision spacings are normalized, while missing scheduled points break the series.
    values = [100] * 5 + [130] * 3
    changed = detect(series(values, caps=["short"] * 6 + ["long"] * 2), P)
    assert any(r["status"] == "interrupted" for r in changed)
    q = series(values)
    missing = detect(q[:6] + q[7:], P, schedule=list(range(1, 9)))
    assert not any(r["status"] == "needs_fresh" for r in missing)
    with pytest.raises(ValueError):
        detect(q + q[-1:], P)


def test_t11_t12_cycles_common_resample_and_censoring():
    a = fixtures(10)
    b = fixtures(15)[::-1]
    a[0].update(number_removed=2, watermelon=True, drops=20)
    a[1].update(number_removed=1, watermelon=True)
    a[2].update(termination_reason="drop_limit")
    d = describe(a)
    assert (
        d["first"] == 0.02
        and d["repeat"] == 0.5
        and d["clears"] == 3
        and d["censored"] == 1
    )
    assert d["clear_per_1000"] == pytest.approx(3000 / 3980)
    assert survival(a)["rmst"] == pytest.approx(39.8)
    result = paired_games({10: a, 11: a}, {10: b, 11: b})
    assert result["delta"] == 5 and result["ci"] == [5, 5]
    with pytest.raises(ValueError):
        paired_games({10: a}, {11: b})
    q = clustered_spearman(
        [1, 1, 2, 2, 3, 3],
        {"f": [1, 1, 2, 2, 3, 3]},
        {"x": [3, 3, 4, 4, 5, 5], "constant": [0] * 6},
        draws=200,
    )
    assert q["f"]["x"]["rho"] == pytest.approx(1) and q["f"]["constant"]["rho"] is None


def test_t13_t15_resources_bad_copy_protection(tmp_path):
    req = SimpleNamespace(
        limits=SimpleNamespace(max_wall_seconds=60),
        resources=SimpleNamespace(gpu_slots=1, estimated_disk_bytes=50),
    )
    for resource in ("wall_s", "gpu_s", "disk_bytes"):
        used = dict(gpu_s=0, wall_s=0, disk_bytes=0)
        used[resource] = 10**12
        with pytest.raises(InterruptedError):
            budget(P, req, **used)
    assert gate(P, [], [], resource_blocked=True) == "resource_blocked"
    assert gate(P, [], [dict(kl=0.1, loss=2.0, grad_norm=1.0)] * 3) == "unstable"
    source = tmp_path / "latest.pt"
    source.write_bytes(b"validated")
    dest = tmp_path / "milestone.pt"
    sha = preserve(source, dest)
    source.write_bytes(b"unrelated")
    with pytest.raises(ValueError):
        preserve(source, dest)
    assert digest(dest) == sha
    rows = [
        dict(epoch=i, milestone=i == 8, first_clear=i == 9, best=i == 10)
        for i in range(13)
    ]
    events = [
        dict(
            status="confirmed",
            baseline=dict(pre=[2, 3, 4, 5, 6]),
            epoch=7,
            through=8,
            confirmation=8,
        )
    ]
    assert protected(rows, events) == [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]


def test_t14_policy_only_call_barrier(monkeypatch):
    import merge_sim

    import planning.search
    import planning.spatial.search
    from planning.policy import Actor
    from planning.spatial.futures import new_world
    from planning.study_eval import decision

    env, _ = new_world()
    ob, _ = env.reset(182)
    actor = Actor(policy_for(RECIPES["nm-spatial-b8-pilot"]["options"]["study"])).eval()

    def denied(*args, **kwargs):
        raise AssertionError("policy must not call simulation or search")

    monkeypatch.setattr(merge_sim, "Simulator", denied)
    monkeypatch.setattr(planning.search, "search", denied)
    monkeypatch.setattr(planning.spatial.search, "greedy", denied)
    batch = {k: np.expand_dims(v, 0) for k, v in ob.items()}
    action = int(decision(actor, batch)[0])
    batch["future_rng"] = np.array([55])
    assert int(decision(actor, batch)[0]) == action and 0 <= action < 512


def test_t06_t13_t14_frozen_model_single_pass_resume_and_replay(tmp_path, monkeypatch):
    from perception.data.schemas import write_json
    from planning.long_horizon import evaluation

    initial = CpuTrial(tmp_path / "jtrial")
    source = initial.options["study"]
    p = source["design"]["protocol"]
    p["panel_games"]["test"] = 2
    # A miniature fixture has its own protocol and receipt directory.
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "read_protocol", lambda: p)
    train(initial)
    write_json(
        initial.path / "manifest.json",
        dict(config_hash=initial.req.config_hash, resolved=source),
    )
    weights = initial.path / "actor.weights.pt"
    sha = digest(weights)
    key = "nm-lh-stage-1"
    q = plan(
        Selection(config_id=key, idempotency_key="panel", checkpoint_id="atest"),
        "cli",
        "b" * 40,
        "jpanel",
    )
    c = CpuTrial(tmp_path / "jpanel")
    c.req = q.model_copy(
        update={"limits": q.limits.model_copy(update={"max_episodes": 2})}
    )
    c.options = deepcopy(RECIPES[key]["options"])
    ev = c.options["study"]["evaluation"]
    ev.update(protocol=p, panel="test")
    c.input = lambda key: weights
    with pytest.raises(ValueError, match="unfrozen"):
        evaluation.run(c)
    pin = dict(actor="atest", job="jtrial", seed=initial.req.seed, sha256=sha, arm="b7")
    ev.update(pin=pin, freeze="fixture")
    with monkeypatch.context() as drain:
        drain.setattr(
            c, "stopping", lambda: getattr(c, "saved", {}).get("stage") == "sealed-game"
        )
        with pytest.raises(InterruptedError):
            evaluation.run(c)
    first = c.path / "replays/clean/000.json.gz"
    sealed = digest(first)
    assert c.saved["data"]["episode"] == 0
    c.resume = c.saved
    result = evaluation.run(c)
    assert result["scored"] == 2 and result["search_calls"] == 0
    assert digest(first) == sealed and digest(weights) == sha
    info = evaluation.read_game(first)
    game = info["game"]
    assert info["replay"]["frames"] and game["telescope_error"] < 1e-8
    assert game["score"] == sum(row["raw_score_delta"] for row in info["decisions"])
    assert game["score"] == sum(cycle["score_delta"] for cycle in info["cycles"])
    assert not any(row["wait_ticks"] for row in info["decisions"])
    assert len(info["replay"]["tokens"]) == game["drops"]
    assert len(info["cycles"]) == 1 + game["number_removed"]
    from planning.long_horizon import panel_data, panels

    reference = json.loads((c.path / "replay_index.json").read_bytes())["clean"][0]
    manifest = json.loads((c.path / "run_manifest.json").read_bytes())
    checked = panel_data.game(info, reference, manifest, "clean")
    assert checked["stage"]["total_mass"] == sum(1 << k for k in checked["tokens"])
    assert panels.arm({41: [checked]})["overall"]["mean"] == game["score"]
    drift = deepcopy(info)
    drift["replay"]["scores"][0] += 1
    with pytest.raises(ValueError, match="decision history"):
        panel_data.game(drift, reference, manifest, "clean")
    broken = deepcopy(info)
    broken["replay"]["merges"][0]["id"] = "unrelated"
    with pytest.raises(ValueError, match="invalid event"):
        panel_data.game(broken, reference, manifest, "clean")
    for name in ("decision_metrics", "episode_metrics", "cycle_events", "eval_episode"):
        assert (c.path / (name + ".parquet")).read_bytes()[:4] == b"PAR1"
    c.resume = None
    with pytest.raises(ValueError, match="claimed"):
        evaluation.run(c)
    with pytest.raises(ValueError, match="claimed"):
        evaluation.claim(tmp_path, "test", sha, panel(p, "test"), "other", resume=True)
    with pytest.raises(ValueError, match="frozen panel"):
        evaluation.inputs(c, ev | dict(pin=pin | dict(sha256="0" * 64)))
    index = initial.path / "checkpoint_index.json"
    c.input = lambda key: index
    first_val = json.loads(index.read_bytes())["checkpoints"][1]
    ev.update(
        panel="confirmation",
        pin=pin | dict(sha256=digest(index), epoch=1, state_sha256=first_val["sha256"]),
    )
    model, checksum, *_ = evaluation.inputs(c, ev)
    assert not model.training and checksum == first_val["sha256"]


def test_t02_t05_p4_uses_p3_optimizer_rng_and_journal_prefix(tmp_path, monkeypatch):
    from perception.data.schemas import write_json
    from planning.long_horizon import protocol

    def setup(name, lo, hi, stage):
        c = CpuTrial(tmp_path / name)
        c.req = c.req.model_copy(
            update={
                "job_id": name,
                "limits": c.req.limits.model_copy(update={"max_steps": hi - lo}),
            }
        )
        s = c.options["study"]
        d = s["design"]
        d["protocol"].update(
            stage_epochs=[1, 1, 2, 4], additional_decisions=[128, 128, 256, 512]
        )
        d.update(
            begin_epoch=lo,
            end_epoch=hi,
            stage=stage,
            checkpoints=list(range(hi + 1)),
            arm="c",
        )
        s["experiment"].update(budget=128 * hi, rollouts=hi - lo)
        return c

    t = setup("jcontinuous", 0, 4, 4)
    train(t)
    a = setup("jp3", 0, 2, 3)
    train(a)
    path = a.path / "latest.pt"
    pin = dict(
        arm="c",
        seed=a.req.seed,
        job="jp3",
        id="ap3",
        sha256=digest(path),
        index_sha256=digest(a.path / "checkpoint_index.json"),
    )
    monkeypatch.setattr(protocol, "FOLDER", tmp_path)
    write_json(tmp_path / "continuations.json", [pin])
    b = setup("jp4", 2, 4, 4)
    b.options["study"]["design"]["initialization"] = "resume"
    b.options["study"]["continuation"] = pin
    b.req = b.req.model_copy(update={"checkpoint_id": "ap3"})
    b.input = lambda kind: path
    train(b)
    assert digest(path) == pin["sha256"]
    assert (b.path / "first-rollout.npz").is_file()
    index = json.loads((b.path / "checkpoint_index.json").read_bytes())
    assert [r["epoch"] for r in index["checkpoints"]] == [2, 3, 4]
    x, y = [load_run(c.path / "latest.pt") for c in (t, b)]
    assert all(torch.equal(x["model"][k], v) for k, v in y["model"].items())
    assert x["extra"]["worlds"]["hashes"] == y["extra"]["worlds"]["hashes"]
    assert x["scheduler"] == y["scheduler"] and x["step"] == y["step"] == 4
    assert torch.equal(x["rng"]["torch"], y["rng"]["torch"])
    assert y["extra"]["counters"]["decisions"] == 512
    assert [
        json.loads(s)["epoch"]
        for s in (b.path / "epochs.jsonl").read_bytes().splitlines()
    ] == [3, 4]
