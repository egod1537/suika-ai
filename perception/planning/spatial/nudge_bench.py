"""VX02 fixed-16 replay study. No changes to the game, PPO, or any trial in progress."""

import argparse
import math
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export
from planning.state import seed_for

from .aim_bench import label
from .futures import CLASSIC, HOLD, new_world, step
from .interval_proposals import public_inputs
from .next_bench import read
from .nudge import APPROACH, PLAN, SIDES, locate, read_handoff, summary, verify
from .supports import disks


def probe(env, p, branch, choice, turn, seed):
    start = env.frame_state()
    initial = env.state_hash()
    snap = env.snapshot("exact")
    target = {label(start["objects"], choice[k]) for k in ("first", "other")}
    trials = {}
    if len(target) != 2:
        raise ValueError("not two distinct fruit")
    for side, a in choice["actions"].items():
        branch.restore(snap)
        branch.reseed_future(seed_for("vx02-hidden", seed, turn))
        _, score, end, cut, meta = step(branch, a)
        contacts = [
            m["tick"] - start["total_ticks"]
            for m in meta["merge_events"]
            if {m["first"], m["second"]} == target
        ]
        remaining = [
            d
            for d in disks(branch.frame_state()["objects"], p, CLASSIC)
            if d["id"] in target
        ]
        if cut or len(contacts) > 1 or contacts and remaining:
            raise ValueError("inconsistent original pair")
        gap = None
        if len(remaining) == 2:
            u, v = remaining
            gap = max(0, math.hypot(u["x"] - v["x"], u["y"] - v["y"]) - u["r"] - v["r"])
        elif contacts:
            gap = 0
        trials[side] = dict(
            action=a,
            score=score,
            dead=int(end),
            pair=len(contacts),
            pair_tick=contacts[0] if contacts else None,
            ticks=meta["physics_ticks"],
            competing=int(gap is None),
            remaining=gap,
        )
    if env.state_hash() != initial:
        raise ValueError("changed root")
    r = dict(
        turn=turn,
        board=initial,
        trials=trials,
        **{k: v for k, v in choice.items() if k not in ("first", "other", "actions")},
    )
    verify(r, p.radii, 512)
    return r


def replay(env, p, branch, g):
    if g["mode"] != "fixed16" or g["termination_reason"] != "gameover" or HOLD != 16:
        raise ValueError("not a fixed-16 archived game")
    ob, _ = env.reset(g["seed"])
    outcome = None
    for turn, row in enumerate(g["trace"], 1):
        if row["waits"] or int(ob["global"][: p.S].argmax()) != row["token"]:
            raise ValueError("replay input changed")
        if turn >= 100 and outcome is None:
            v = ob["objects"][ob["object_mask"], 2:4].astype(float) * p.velocity
            found = locate(*public_inputs(env, ob, p), v, p.radii)
            if found:
                outcome = probe(env, p, branch, found, turn, g["seed"])
        ob, _, end, cut, meta = step(env, row["action"])
        if (
            cut
            or end != (turn == len(g["trace"]))
            or meta["turn"] != turn
            or meta["total_physics_ticks"] != row["ticks"]
            or env.score != row["score"]
        ):
            raise ValueError("different trajectory")
    if turn != g["drops"] or g["score"] != env.score:
        raise ValueError("short game")
    return outcome


def analyze(rows):
    if not rows or len({q["episode"] for q in rows}) != len(rows):
        raise ValueError("unpaired sample")
    result = {"all": summary(rows, True)}
    for key, moving in (("approaching", True), ("other", False)):
        sample = [q for q in rows if (q["closing"] > APPROACH) == moving]
        result[key] = summary(sample, True) if sample else None
    return result


def run(folder, path, out):
    cfg = read(PLAN)
    w, p = new_world()
    branch, _ = new_world()
    reference = read_handoff(path, p.radii)
    if (
        cfg["scheduler_enabled"]
        or tuple(cfg["positions"]) != SIDES
        or len(reference) != 251
    ):
        raise ValueError("different plan or handoff")
    contract = read(folder / "motion-probe-128.json")["contract"]
    rows = []
    excluded = []
    seeds = set()
    for i in range(128):
        batch = read(folder / "motion-v2" / f"{i:03}.json")
        g = batch["games"][0]
        if batch["contract"] != contract or g["seed"] in seeds:
            raise ValueError("source mismatch")
        seeds.add(g["seed"])
        data = replay(w, p, branch, g)
        if data:
            rows.append(dict(episode=i, **data))
        else:
            excluded.append(i)
        if (i + 1) % 16 == 0:
            print(i + 1, len(rows), flush=True)
    previous = dict(
        source=digest(path),
        all=summary(list(reference.values())),
        witnesses={str(k): reference[k] for k in (1016, 126048)},
    )
    current = dict(
        profile=p.config_hash,
        contract=contract,
        excluded=excluded,
        split_threshold=APPROACH,
        **analyze(rows),
    )
    export(
        out / "vx02.json",
        dict(id="VX02", plan=digest_obj(cfg), previous=previous, current=current),
    )
    export(out / "vx02-rows.json", rows)
    print(current["all"]["total"])
    print(current["all"]["far_common"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    run(args.folder, args.archive, args.output)
