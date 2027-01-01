"""Replayable training data for high-scoring web states."""

from collections import Counter
from dataclasses import asdict, replace

import pytest
import torch

from perception.data.parallel import plan
from perception.data.provider_simulator import capture_policy
from perception.data.provider_web import (
    capture_actor,
    configuration,
    trajectory,
    web_profile,
)
from perception.data.schemas import digest
from perception.data.validate import tasks
from planning.policy import Actor
from planning.rollout import spec_for


def test_mixed_capture_is_preassigned_and_disjoint():
    assert [capture_policy(i) for i in range(3)] == ["random", "heuristic", "greedy"]
    assert Counter(capture_policy(i, mixed=True) for i in range(9)) == {
        "random": 1,
        "heuristic": 1,
        "greedy": 1,
        "actor": 6,
    }
    large = tasks(10000, 100, 417647)
    others = tasks(100, 10, 167183) + tasks(1000, 50, 379753)
    assert set(t["seed"] for t in large).isdisjoint(t["seed"] for t in others)
    for split in ("train", "val", "test"):
        selected = [
            capture_policy(t["seed"], mixed=True) for t in large if t["split"] == split
        ]
        assert 0 < selected.count("actor") < len(selected)


def test_mixed_capture_binds_the_policy_and_replays_commands(tmp_path):
    from merge_sim import Simulator

    spec = spec_for("surface")
    path = tmp_path / "actor.pt"
    torch.save(
        dict(format="actor-only-v1", spec=asdict(spec), model=Actor(spec).state_dict()),
        path,
    )
    cfg = {"seed": 417647}
    configuration(cfg, 10)
    pure, _ = plan(cfg, 100)
    cfg.update(capture_actor=str(path), actor_sha256=digest(path))
    mixed, _ = plan(cfg, 100)
    assert mixed["actor_sha256"] == digest(path) and "capture_actor" not in mixed
    assert mixed["pipeline_hash"] != pure["pipeline_hash"]
    p = web_profile()
    with pytest.raises(ValueError, match="does not match"):
        capture_actor(cfg, replace(p, config_hash="other"))
    choose = capture_actor(cfg, p)
    sample = trajectory(325, p, "actor", 10, choose)
    env = Simulator(cfg["simulator"], debug_events=True)
    env.reset(325)
    for a in sample.actions:
        assert a == choose(env.observe())
        env.step_classic(a, spec.hold_ticks)
    assert env.state_hash() == sample.final_hash
    with pytest.raises(ValueError, match="invalid capture policy"):
        trajectory(325, p, "actor", 10)
    torch.save(
        dict(
            format="actor-only-v1",
            spec=asdict(replace(spec, config_hash="other")),
            model=Actor(spec).state_dict(),
        ),
        path,
    )
    with pytest.raises(ValueError, match="does not match"):
        capture_actor(cfg | {"actor_sha256": digest(path)}, p)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        plan(cfg, 100)
    with pytest.raises(ValueError, match="hash mismatch"):
        capture_actor(cfg, p)
