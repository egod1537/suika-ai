"""Audit a validation actor against the sealed decisions before a silent web replay.

The study observation comes from the simulator. This is deliberately a different
source and artifact contract from an RGB closed-loop evaluation.
"""

import numpy as np

from experiment_runtime.studies import CLASSIC as STUDY
from experiment_runtime.worker import read
from perception.adapters.web import CLASSIC as WEB

from .policy import load_actor
from .study_eval import decision


def select_validation(rows, job):
    if not rows or len({r["model_version"] for r in rows}) != 1:
        raise ValueError("need one selected validation epoch")
    for idx, row in enumerate(rows):
        version, sep, epoch = row["model_version"].rpartition("-")
        if (
            version != job
            or not sep
            or not epoch.isdecimal()
            or row["episode"] != idx
            or row["split"] != "val"
            or row["termination_reason"] != "gameover"
            or row["illegal"]
            or not 0 < row["drops"] < 2000
            or row["decisions"] != len(row["actions"])
            or row["decisions"] != len(row["durations"])
            or row["drops"] != sum(a < 512 for a in row["actions"])
            or not all(type(a) is int and 0 <= a < 517 for a in row["actions"])
            or not all(type(d) is int and d > 0 for d in row["durations"])
            or sum(row["durations"]) != row["ticks"]
        ):
            raise ValueError("invalid validation trace")
    return max(rows, key=lambda row: row["score"])


def verify(actor, row, stopping):
    from merge_sim import Simulator

    spec = actor.spec
    if getattr(spec, "feature_set", None) in ("F2", "F3"):
        raise ValueError("training motion labels are not replay inputs")
    native = Simulator(STUDY)
    env = Simulator(WEB, debug_events=True)
    ob, _ = native.reset(row["seed"])
    env.reset(row["seed"])
    commands = []
    successive = ticks = 0
    for i, (a, duration) in enumerate(
        zip(row["actions"], row["durations"], strict=True)
    ):
        if stopping():
            raise InterruptedError
        if not native.can_drop() or not env.can_drop():
            raise ValueError("unexpected cooldown")
        batch = {k: np.expand_dims(v, 0) for k, v in ob.items()}
        action = int(
            decision(actor, batch, armed=bool(commands), successive=successive)[0]
        )
        if a != action:
            raise ValueError(f"actor action changed at {i}")
        if a < 512:
            if not ob["action_mask"][a] or not env.observe()["action_mask"][a]:
                raise ValueError("masked drop")
            x = env.action_position(a)
            env.begin_desktop_decision_at_position(a, x)
            commands.append(
                dict(tick=ticks, position=x, action=a, after=env.state_hash())
            )
            args = dict(drop_bin=a, hold_ticks=spec.hold_ticks)
            successive = 0
        else:
            if not commands or successive >= spec.max_waits:
                raise ValueError("invalid wait")
            args = dict(wait_ticks=spec.wait_ticks[a - 512])
            successive += 1
        ob, _, term, trunc, info = native.step_classic_interval(**args)
        if info["error"] or trunc or info["physics_ticks"] != duration:
            raise ValueError(f"duration changed at {i}")
        for _ in range(duration):
            env.tick()
        ticks += duration
        if (
            env.score != info["score"]
            or env.frame_state()["total_ticks"] != ticks
            or info["turn"] != len(commands)
            or env.is_finished() != term
            or term != (i + 1 == row["decisions"])
        ):
            raise ValueError(f"interval changed at {i}")
    if (
        not env.is_finished()
        or env.score != row["score"]
        or ticks != row["ticks"]
        or len(commands) != row["drops"]
        or commands[0]["tick"] != 0
    ):
        raise ValueError("terminal trace mismatch")
    return dict(
        seed=row["seed"],
        length=len(commands),
        commands=commands,
        score=row["score"],
        game_ticks=ticks,
        final_hash=env.state_hash(),
        terminal=True,
        error=None,
        decisions=row["decisions"],
        model_version=row["model_version"],
    )


def validation_replay(c):
    meta = read(c.path / "inputs.json")
    model, scores = meta["checkpoint"], meta["dataset"]
    if (
        model["job"] != scores["job"]
        or model["kind"] != "actor"
        or scores["kind"] != "scores"
    ):
        raise ValueError("actor and validation scores must have the same producer")
    src = c.input("dataset")
    rows = read(src)
    row = select_validation(rows, model["job"])
    actor = load_actor(c.input("checkpoint"), model["hash"])
    audited = verify(actor, row, c.stopping)
    return (
        src,
        dict(
            format="study-validation-v1",
            bundle=model["hash"],
            episodes=[dict(terminal=True, error=None) for _ in rows],
        ),
        row["episode"],
        audited,
    )
