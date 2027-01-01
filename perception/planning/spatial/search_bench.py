"""Resumable local Windows evaluation. Mac runs use the supervised scheduler."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import revision
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.parallel import bounded, workers
from planning.state import seed_for

from .futures import STREAMS, actor_move, legacy, new_world, restore, rollout, step
from .search import DEFAULT, greedy, mcts


def branch(task):
    folder, row, contract = task
    path = folder / "branches" / f"{row['index']:04}.json"
    if path.is_file():
        saved = json.loads(path.read_bytes())
        if saved["contract"] != contract or saved["snapshot"] != row["state_hash"]:
            raise ValueError("stale branch")
        return row["index"]
    env, p, ob = restore(row)
    trial = greedy(env, p, seed_for("spatial-branch", row["index"]))
    outcomes = {}
    if trial["g1"] != trial["g0"]:
        snap = env.snapshot("exact")
        actor = legacy(folder / "inputs/legacy.pt")
        for stream in range(STREAMS):
            for key in ("g0", "g1"):
                env.restore(snap)
                data = rollout(row, "ppo", stream, env, p, ob, actor, trial[key])
                outcomes.setdefault(key, []).append(data)
            a, b = outcomes["g0"][-1]["tokens"], outcomes["g1"][-1]["tokens"]
            if a[: len(b)] != b[: len(a)]:
                raise ValueError("different token prefix")
    write_json(
        path,
        dict(
            contract=contract,
            snapshot=row["state_hash"],
            trial=trial,
            outcomes=outcomes,
        ),
    )
    return row["index"]


def game(task):
    folder, arm, idx, contract = task
    path = folder / "search-games" / f"{arm}-{idx:03}.json"
    if path.is_file():
        saved = json.loads(path.read_bytes())
        if saved["contract"] != contract:
            raise ValueError("stale search budget")
        return arm, idx, saved["score"]
    env, p = new_world()
    seed = seed_for("spatial-search-game-v1", idx)
    ob, _ = env.reset(seed)
    actor = legacy(folder / "inputs/legacy.pt") if arm == "ppo" else None
    rng = np.random.default_rng(seed_for("spatial-random", idx))
    ticks = clears = 0
    high = -1
    actions = []
    tokens = []
    stats = []
    started = time.perf_counter()
    for i in range(200000):
        t = time.perf_counter()
        plan_seed = seed_for("spatial-planning-v1", idx, i)
        tokens.append(int(ob["global"][: p.S].argmax()))
        if arm in ("g0", "g1"):
            out = greedy(env, p, plan_seed)
            a = out[arm]
            record = {
                k: v
                for k, v in out.items()
                if k not in ("raw", "terminal", "options", "e")
            }
        elif arm in ("m0", "m1"):
            a, record = mcts(env, p, plan_seed, arm == "m1")
        else:
            a = (
                actor_move(actor, ob)
                if arm == "ppo"
                else int(rng.choice(np.flatnonzero(ob["action_mask"])))
            )
            record = dict(
                elapsed_s=time.perf_counter() - t,
                ticks=0,
                simulations=0,
                calls=0,
                clones=0,
            )
        stats.append(record)
        actions.append(a)
        ob, _, term, trunc, info = step(env, a)
        ticks += info["physics_ticks"]
        for event in info["merge_events"]:
            clears += int(is_double(event, p))
            if event["result_type"] is not None:
                high = max(high, event["result_type"])
        if term or trunc:
            break
        if (i + 1) % 25 == 0:
            write_json(
                path.with_suffix(".progress"),
                dict(
                    drops=i + 1, score=env.score, elapsed=time.perf_counter() - started
                ),
            )
    write_json(
        path,
        dict(
            contract=contract,
            arm=arm,
            episode=idx,
            seed=seed,
            score=env.score,
            ticks=ticks,
            drops=len(actions),
            clears=clears,
            top=high == p.K - 1,
            terminal=bool(term),
            censored=bool(trunc),
            actions=actions,
            tokens=tokens,
            stats=stats,
            elapsed=time.perf_counter() - started,
            rss=psutil.Process().memory_info().rss,
        ),
    )
    path.with_suffix(".progress").unlink(missing_ok=True)
    return arm, idx, env.score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["branches", "games"])
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument(
        "--arms",
        nargs="+",
        choices=("g0", "g1", "m0", "m1", "random", "ppo"),
        default=["g0", "g1", "random", "ppo"],
    )
    args = ap.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if not (
        args.count >= 1 and args.start >= 0 and len(set(args.arms)) == len(args.arms)
    ):
        raise ValueError("invalid search budget")
    folder = args.folder
    source = json.loads((folder / "source-manifest.json").read_bytes())
    if source["snapshots"] != digest(folder / "snapshots.json") or source[
        "actor"
    ] != digest(folder / "inputs/legacy.pt"):
        raise ValueError("changed source")
    spec = dict(
        source=source["snapshots"],
        actor=source["actor"],
        settings=DEFAULT.as_dict(),
        profile=source["profile"],
        native=source["native"],
        g_width=64,
        m_sims=64,
        m_horizon=3,
        m_width=8,
        gamma=0.995,
        streams=STREAMS,
        implementation="spatial-search-v1",
    )
    signature = digest_obj(spec)
    dst = folder / ("branches" if args.stage == "branches" else "search-games")
    dst.mkdir(exist_ok=True)
    manifest = dst / "manifest.json"
    if not manifest.exists():
        write_json(manifest, dict(spec=spec, signature=signature, commit=revision()))
    elif json.loads(manifest.read_bytes())["signature"] != signature:
        raise ValueError("changed search settings")
    if args.stage == "branches":
        tasks = [
            (folder, row, signature)
            for row in json.loads((folder / "snapshots.json").read_bytes())[
                args.start : args.start + args.count
            ]
        ]
        run = branch
    else:
        tasks = [
            (folder, arm, idx, signature)
            for idx in range(args.start, args.start + args.count)
            for arm in args.arms
        ]
        run = game
    t = time.monotonic()
    with workers(args.workers, force=True) as pool:
        for n, res in enumerate(bounded(pool, run, tasks, args.workers), 1):
            if n == 1 or n % 5 == 0 or run is game:
                print(n, len(tasks), res, round(time.monotonic() - t), flush=True)


if __name__ == "__main__":
    main()
