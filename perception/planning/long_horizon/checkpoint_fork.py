"""Read only pinned, locally produced training states. Never unpickle arbitrary uploads."""

import hashlib
from dataclasses import asdict

import torch

from perception.data.schemas import digest
from perception.training.checkpoint import load_run


def model_hash(model, *, actor=True):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if actor and name.startswith(("critic.", "auxiliary.")):
            continue
        h.update(name.encode())
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def parent(c, spec, study):
    from experiment_runtime.strategy import PARENTS

    pin = study["s0"]
    if pin not in PARENTS.values() or c.req.checkpoint_id != pin["id"]:
        raise ValueError("wrong S0 checkpoint")
    path = c.input("checkpoint")
    if (
        path.parent.name != pin["job"]
        or path.name != "latest.pt"
        or digest(path) != pin["sha256"]
    ):
        raise ValueError("S0 does not match pinned training run")
    state = load_run(path)
    identity = state["identity"]
    original = state["arguments"]["study"]
    if (
        identity["algorithm"] != "ppo"
        or identity["spec"] != asdict(spec)
        or PARENTS[str(identity["seed"])] != pin
        or original["experiment"]["id"] != "a00"
        or original["ppo"] != study["ppo"]
        or original["model"] != study["model"]
        or original["reward"] != study["reward"]
        or state["extra"]["counters"]["decisions"] != 999424
        or not all(
            torch.isfinite(tensor).all().item() for tensor in state["model"].values()
        )
    ):
        raise ValueError("S0 training contract changed")
    return state


def fork_weights(trainer, state, mode):
    """Share the actor and encoder. Keep a paired reset control and a full-state pilot."""
    if mode not in ("actor", "full"):
        raise ValueError("unknown fork")
    trainer.model.load_state_dict(state["model"], strict=True)
    actor = model_hash(trainer.model)
    original = model_hash(trainer.model, actor=False)
    if mode == "actor":
        trainer.model.critic.reset_parameters()
        if trainer.opt.state:
            raise ValueError("reset branch has optimizer history")
    else:
        # Both full-state pilots restart the same LR schedule, including warmup.
        trainer.opt.load_state_dict(state["optimizer"])
        for group, lr in zip(
            trainer.opt.param_groups, trainer.schedule.get_last_lr(), strict=True
        ):
            group["lr"] = lr
    if model_hash(trainer.model) != actor:
        raise ValueError("shared representation changed during fork")
    return dict(
        mode=mode,
        actor_hash=actor,
        source_model_hash=original,
        model_hash=model_hash(trainer.model, actor=False),
        optimizer_reset=mode == "actor",
        critic_reset=mode == "actor",
        scheduler="paired_reheat",
        env="fresh",
        rng="paired_reseed",
        rollout_reused=False,
        normalizer="fixed scale, no running state",
        optimizer_slots=len(trainer.opt.state),
    )


def restore_training(trainer, state):
    """Resume at a sealed update boundary. No rollout is interpolated or partially reused."""
    from perception.training.checkpoint import restore_rng

    trainer.model.load_state_dict(state["model"])
    trainer.opt.load_state_dict(state["optimizer"])
    trainer.schedule.load_state_dict(state["scheduler"])
    trainer.step = state["step"]
    trainer.epoch = state["epoch"]
    trainer.previous = state["seconds"]
    trainer.extra = state["extra"].copy()
    restore_rng(state["rng"])


def start(trainer, study):
    import json

    from experiment_runtime.paths import confined, run_dir

    from .protocol import FOLDER

    c = trainer.c
    design = study["design"]
    init = design["initialization"]
    if c.resume:
        return trainer.extra["fork"]
    if init == "scratch":
        return dict(
            mode=init,
            actor_hash=model_hash(trainer.model),
            model_hash=model_hash(trainer.model, actor=False),
            optimizer_reset=True,
            critic_reset=False,
            normalizer="fixed scale, no running state",
            scheduler="new",
            env="fresh",
            rng="paired_reseed",
            rollout_reused=False,
            pretrain={},
            start_ticks=0,
            start_seconds=0.0,
        )
    if init == "resume":
        pin = study["continuation"]
        source = c.input("checkpoint")
        if (
            pin not in json.loads((FOLDER / "continuations.json").read_bytes())
            or pin["job"] != source.parent.name
            or pin["id"] != c.req.checkpoint_id
            or source.name != "latest.pt"
            or digest(source) != pin["sha256"]
        ):
            raise ValueError("unverified continuation")
        state = load_run(source)
        old = state["arguments"]["study"]
        previous = old["design"]
        if (
            state["identity"]["spec"] != asdict(trainer.spec)
            or state["identity"]["seed"] != c.req.seed
            or state["epoch"] != design["begin_epoch"]
            or previous["arm"] != design["arm"]
            or previous["stage"] != 3
            or any(
                old[k] != study[k] for k in ("spatial", "model", "ppo", "reward", "env")
            )
            or previous["protocol"] != design["protocol"]
            or previous["schedule_decisions"] != design["schedule_decisions"]
            or state["extra"]["counters"]["decisions"]
            != design["protocol"]["additional_decisions"][2]
        ):
            raise ValueError("P4 must restore the identical P3 treatment")
        restore_training(trainer, state)
        # Carry learning state and counters, but the new job owns a separate selection ledger.
        trainer.extra.pop("selected", None)
        return trainer.extra["fork"] | dict(
            mode="resume",
            previous=pin,
            scheduler="continued",
            env="journal",
            rng="restored",
            critic_reset=False,
            optimizer_reset=False,
            start_ticks=state["extra"]["counters"]["total_ticks"],
            start_seconds=state["seconds"],
            continuation_actor_hash=model_hash(trainer.model),
        )
    state = parent(c, trainer.spec, study)
    audit = design["s0_reproduction"][str(state["identity"]["seed"])]
    report = confined(run_dir(audit["job"]), "baseline_manifest.json")
    if digest(report) != audit["sha256"]:
        raise ValueError("missing P0 verification")
    p0 = json.loads(report.read_bytes())
    fork = fork_weights(trainer, state, init)
    if (
        fork["actor_hash"] != p0["actor_hash"]
        or p0["pin"] != study["s0"]
        or p0["validation_reproduced"] != 24
        or p0["resume"]["worlds_verified"] != 16
    ):
        raise ValueError("corrupt P0 verification")
    counters = state["extra"]["counters"]
    return fork | dict(
        parent=study["s0"],
        pretrain=dict(
            seed=state["identity"]["seed"],
            decisions=counters["decisions"],
            drops=counters["total_drops"],
            ticks=counters["total_ticks"],
            updates=state["step"],
            wall_s=state["seconds"],
        ),
        start_ticks=0,
        start_seconds=0.0,
    )
