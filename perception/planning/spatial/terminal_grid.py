"""Enumerate final decisions of archived fixed-16 PPO games, at 512 positions.

The chosen action is the recorded policy output. The 16-slot lists are
counterfactual search opportunities on the same visible board. PPO did not
search any of them. Nothing in this diagnostic changes a rollout or a policy.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers
from planning.state import seed_for

from .futures import new_world, step
from .interval_proposals import reserve_proposals
from .next_bench import read
from .selected import speed
from .terminal_audit import WAITS, report, view


def prefix(game):
    if (
        game["mode"] != "fixed16"
        or game["termination_reason"] != "gameover"
        or len(game["trace"]) != game["drops"]
        or not game["drops"]
    ):
        raise ValueError("expected a completed fixed-16 PPO game")
    world, p = new_world()
    ob, _ = world.reset(game["seed"])
    for i, item in enumerate(game["trace"], 1):
        if (
            item["waits"]
            or item["token"] != int(ob["global"][: p.S].argmax())
            or not ob["action_mask"][item["action"]]
        ):
            raise ValueError("unexpected action history")
        if i == game["drops"]:
            break
        ob, _, end, cut, info = step(world, item["action"])
        if (
            end
            or cut
            or world.score != item["score"]
            or info["turn"] != i
            or info["total_physics_ticks"] != item["ticks"]
        ):
            raise ValueError("changed historical prefix")
    if p.actions != 512 or not ob["action_mask"].all():
        raise ValueError("incomplete grid")
    return world, p, ob


def probe(branch, root, action, before, turn):
    branch.restore(root)
    branch.begin_desktop_decision_at_position(action, branch.action_position(action))
    while not branch.is_finished() and not branch.can_drop():
        branch.tick()
    row = dict(trial_action=action)
    previous = 0
    for w in WAITS:
        for _ in range(w - previous):
            if branch.is_finished():
                break
            branch.tick()
        previous = w
        info = branch.last_result()[-1]
        if (
            info["turn"] != turn
            or info["error"]
            or branch.is_truncated()
            or (not branch.is_terminated() and not branch.can_drop())
            or sum(m["points"] for m in info["merge_events"]) != branch.score - before
        ):
            raise ValueError("bad final action")
        row[f"live_{w}"] = int(not branch.is_finished())
        row[f"points_{w}"] = branch.score - before
        row[f"ticks_{w}"] = info["total_physics_ticks"]
    return row


def measure(game):
    world, p, ob = prefix(game)
    last = game["trace"][-1]
    actual = last["action"]
    seed = game["seed"]
    pre = world.state_hash()
    root = world.snapshot("exact")
    tie = seed_for("terminal-grid-512", seed)
    lists = dict(
        original={actual},
        plain16=set(reserve_proposals(world, ob, p, tie, reserve=0)),
        reserve16=set(reserve_proposals(world, ob, p, tie, reserve=4)),
        uniform16=set(np.linspace(0, 511, 16).round().astype(int).tolist()),
    )
    branch, _ = new_world()
    common = dict(
        seed=seed,
        turn=game["drops"],
        current=last["token"],
        preview=int(ob["global"][p.S : 2 * p.S].argmax()),
        final_action=actual,
    )
    rows = []
    for a in [actual, *[i for i in range(512) if i != actual]]:
        q = probe(branch, root, a, world.score, game["drops"])
        if a == actual and (
            q["live_16"]
            or q["ticks_16"] != last["ticks"]
            or q["points_16"] + world.score != last["score"]
            or last["score"] != game["score"]
        ):
            raise ValueError("different observed terminal choice")
        rows.append(common | q | {k: int(a in actions) for k, actions in lists.items()})
    if world.state_hash() != pre:
        raise ValueError("changed parent")
    return dict(
        root=pre,
        maximum_speed=speed(ob, p),
        rows=sorted(rows, key=lambda q: q["trial_action"]),
    )


def checked(task):
    folder, index, contract, signature = task
    source = folder / "motion-v2" / f"{index:03}.json"
    item = read(source)
    if item["contract"] != contract:
        raise ValueError("different motion benchmark")
    game = item["games"][0]
    tag = digest_obj([signature, index, digest(source)])
    path = folder / "terminal-512" / f"{index:03}.json"
    if not path.exists():
        raw = measure(game)
        view(raw["rows"], 512, 16)
        block = dict(**raw, receipt=tag)
        write_json(path, dict(**block, sha=digest_obj(block)))
    record = read(path)
    if record.pop("sha") != digest_obj(record) or record["receipt"] != tag:
        raise ValueError("different terminal replay")
    trials = record["rows"]
    board = view(trials, 512, 16)
    if (
        board["seed"] != game["seed"]
        or board["turn"] != game["drops"]
        or board["action"] != game["trace"][-1]["action"]
        or sum(r["uniform16"] for r in trials) != 16
        or sum(r["original"] for r in trials) != 1
    ):
        raise ValueError("different observed game")
    for w in WAITS:
        board["trials"][str(w)]["uniform16"] = sum(
            q["uniform16"] * q[f"live_{w}"] for q in trials
        )
    return dict(**board, index=index, speed=record["maximum_speed"])


def summarize(results):
    summary = report(results, 16)
    for w in WAITS:
        rows = [b["trials"][str(w)] for b in results]
        stats = summary["waits"][str(w)]
        if stats.pop("original") != stats["chosen"]:
            raise ValueError("PPO made one choice")
        stats["uniform16"] = sum(bool(q["uniform16"]) for q in rows)
        for method in ("uniform16", "plain16", "reserve16"):
            stats[method + "_missing"] = stats["any"] - stats[method]
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    args = ap.parse_args()
    f = args.folder
    archive = read(f / "motion-probe-128.json")
    if not 0 < args.count <= archive["n"] == 128:
        raise ValueError("invalid game count")
    (f / "terminal-512").mkdir(exist_ok=True)
    sig = digest_obj(
        [
            archive["contract"],
            digest(Path(__file__)),
            digest(Path(__file__).with_name("interval_proposals.py")),
        ]
    )
    tasks = [(f, i, archive["contract"], sig) for i in range(args.count)]
    start = time.monotonic()
    results = []
    with workers(args.workers, force=True) as pool:
        for i, row in enumerate(bounded(pool, checked, tasks, args.workers), 1):
            results.append(row)
            print(
                i,
                args.count,
                row["index"],
                row["trials"]["16"]["live"],
                round(time.monotonic() - start),
                flush=True,
            )
    results.sort(key=lambda b: b["index"])
    summary = summarize(results)
    write_json(
        f / f"terminal-512-{args.count}.json",
        dict(contract=sig, summary=summary, rows=results),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
