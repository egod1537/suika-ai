"""Compare two more S0 updates with and without a serialization boundary."""

import math

import numpy as np

from perception.data.schemas import digest, write_json
from perception.training import checkpoint
from planning.policy import ActorCritic
from planning.ppo import update
from planning.rollout import Worlds, collect
from planning.study_policy import policy_for
from planning.train_utils import Training, initialize

from .checkpoint_fork import model_hash, parent, restore_training


def run(c):
    init = c.options["study"]
    device = c.options["device"]
    initialize(c.req.seed, device)
    spec = policy_for(init)
    source = parent(c, spec, init)
    cfg = source["arguments"]
    if cfg["device"] != device:
        raise ValueError("cannot switch devices during exact resume")
    study = cfg["study"]
    seed = c.req.seed

    def load(s):
        t = Training(c, cfg, spec, "ppo")
        t.optimizer(
            cfg["update_epochs"]
            * math.ceil(study["experiment"]["budget"] / cfg["minibatch"])
        )
        old = ActorCritic(spec).requires_grad_(False)
        restore_training(t, s)
        worlds = Worlds(
            cfg["envs"],
            c.req.resources.cpu_workers,
            seed,
            t.extra["worlds"],
            spec=spec,
            study=study,
        )
        return t, old, worlds

    def advance(state, index):
        t, old, w = state

        def pulse(*args):
            if c.stopping():
                raise InterruptedError
            c.progress("exact-continuation", index, 3, "rollouts")

        old.load_state_dict(t.model.state_dict())
        data = collect(w, old, cfg["horizon"], t.epoch, cfg, progress=pulse)
        result = update(t, data, t.epoch, pulse)
        t.epoch += 1
        return dict(
            epoch=t.epoch,
            step=t.step,
            actor=model_hash(t.model),
            weights=model_hash(t.model, actor=False),
            hashes=w.env.state_hashes(),
            losses=result["loss"],
            lr=result["lr"],
            actions=data.raw["actions"].copy(),
            reward=data.raw["raw_score"].copy(),
        )

    live = load(source)
    first = advance(live, 0)
    t, _, w = live
    split = c.path / "split.pt"
    checkpoint.save(
        split,
        dict(
            identity=t.identity,
            model=t.model.state_dict(),
            optimizer=t.opt.state_dict(),
            scheduler=t.schedule.state_dict(),
            step=t.step,
            epoch=t.epoch,
            seconds=t.elapsed(),
            rng=checkpoint.rng_state(device),
            extra=dict(worlds=w.state()),
        ),
    )
    straight = advance(live, 1)
    resumed = load(checkpoint.load_run(split))
    replay = advance(resumed, 2)
    x = t.model.state_dict()
    other = resumed[0].model.state_dict()
    errors = [
        (x[k].cpu().float() - other[k].cpu().float()).abs().max().item()
        for k in x
        if x[k].numel()
    ]
    checks = dict(
        counters=straight["step"] == replay["step"]
        and straight["epoch"] == replay["epoch"],
        lr=straight["lr"] == replay["lr"],
        actor_equal=straight["actor"] == replay["actor"],
        weights_equal=straight["weights"] == replay["weights"],
        worlds_equal=straight["hashes"] == replay["hashes"],
        actions_equal=bool(np.array_equal(straight["actions"], replay["actions"])),
        base_equal=bool(np.array_equal(straight["reward"], replay["reward"])),
        source_unchanged=digest(c.input("checkpoint")) == init["s0"]["sha256"],
    )
    report = dict(
        checks=checks,
        source=init["s0"],
        split_sha=digest(split),
        device=device,
        weight_atol=1e-5,
        parameter_max_abs=max(errors),
        first_update=first["epoch"],
        second_update=straight["epoch"],
        step=straight["step"],
        loss_delta=abs(straight["losses"] - replay["losses"]),
        lr=straight["lr"],
        policy_version=straight["epoch"],
        loss_of_rollouts=0,
        exact=all(checks.values()),
        within_tolerance=max(errors) <= 1e-5
        and all(
            checks[k]
            for k in (
                "counters",
                "lr",
                "worlds_equal",
                "actions_equal",
                "base_equal",
                "source_unchanged",
            )
        ),
    )
    write_json(c.path / "exact.json", report)
    c.output("exact-resume", "exact.json")
    return report
