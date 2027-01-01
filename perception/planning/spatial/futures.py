"""Offline, episode-split, matched rollouts from replayable Classic decisions.

The simulator is confined to the data collection side. The greedy continuation
actually tries two spatially separated legal proposals. G0/G1 use a separate
64-action experiment. Restore the saved prefix before each new future stream.
"""

import argparse
import json
import os
import platform
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import revision
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.parallel import bounded, workers
from planning.state import Profile, candidates, seed_for

LEGACY = "2c3ce8ca05db5d97791d566438a983323047d0d5df1319415caa5a8504d291a3"
HORIZONS = (5, 20, 50)
HOLD = 16
STREAMS = 8


def new_world():
    from merge_sim import Simulator

    env = Simulator(CLASSIC)
    return env, Profile.of(env, CLASSIC, classic=True)


@lru_cache(maxsize=1)
def legacy(path):
    import torch
    from planning.policy import load_actor

    torch.set_num_threads(1)
    return load_actor(path, LEGACY)


def actor_move(actor, ob):
    from planning.study_eval import decision

    batch = {k: np.expand_dims(v, 0) for k, v in ob.items()}
    return int(decision(actor, batch)[0])


def step(env, action):
    ob, reward, term, trunc, info = env.step_classic_interval(
        drop_bin=action, hold_ticks=HOLD
    )
    if info["error"]:
        raise RuntimeError(info["termination_reason"])
    return ob, int(reward), term, trunc, info


def opening(seed, source, folder, actions=()):
    env, p = new_world()
    ob, _ = env.reset(seed)
    rng = np.random.default_rng(seed_for("spatial-source-policy", seed))
    prefix, frames = [], []
    while not env.is_finished() and len(prefix) < 600:
        if source == "history" and len(prefix) == len(actions):
            break
        if prefix:
            state = env.frame_state()
            objs = state["objects"]
            height = max((o["y"] + p.radii[o["type"]] for o in objs), default=0)
            frames.append(
                dict(
                    turn=len(prefix),
                    score=env.score,
                    tick=state["total_ticks"],
                    clearance=state["danger_line"] - height,
                    max_kind=max((o["type"] for o in objs), default=-1),
                    state_hash=env.state_hash(),
                    current=state["current_token"],
                    next=state["next_token"],
                    objects=[[o["id"], o["type"], o["x"], o["y"]] for o in objs],
                )
            )
        if source == "history":
            a = actions[len(prefix)]
        elif source == "ppo":
            a = actor_move(legacy(folder / "inputs/legacy.pt"), ob)
        elif source == "random":
            a = int(rng.choice(np.flatnonzero(ob["action_mask"])))
        elif source == "score-greedy":
            a = score_greedy(env, ob, p, seed_for("spatial-open", len(prefix)))
        else:
            a = candidates(env, ob, p, 1)[0]
        ob, *_ = step(env, a)
        prefix.append(a)
    return frames, prefix


def score_greedy(env, ob, p, plan_seed):
    options = candidates(env, ob, p, 2)
    snap = env.snapshot("exact")
    from merge_sim import Simulator

    branch = Simulator(CLASSIC)
    scores = []
    for a in options:
        branch.restore(snap)
        branch.reseed_future(plan_seed)
        scores.append(step(branch, a)[1])
    return options[int(np.argmax(scores))]


def sample_episode(task):
    folder, episode, item = task
    source = ("ppo", "random", "heuristic", "ppo", "heuristic", "score-greedy")[
        episode % 6
    ]
    if item:
        source = "history"
    seed = item["seed"] if item else seed_for("spatial-source-v1", episode)
    cache = folder / "episodes" / f"{episode:04}.json"
    identity = digest_obj(
        [source, seed, LEGACY, item, digest(CLASSIC), digest(Path(__file__))]
    )
    if cache.is_file():
        stored = json.loads(cache.read_bytes())
        if stored["identity"] != identity:
            raise ValueError("stale source game")
        data, prefix = stored["frames"], stored["prefix"]
    else:
        data, prefix = opening(seed, source, folder, item["actions"] if item else ())
        write_json(cache, dict(identity=identity, frames=data, prefix=prefix))
    return seed, source, item, data, prefix


def collect(folder, target, pool):
    """Balance phases within episodes and split at the original episode level."""
    path = folder / "snapshots.json"
    if path.is_file():
        data = json.loads(path.read_bytes())
        if len(data) == target:
            return data
        raise ValueError("use a new output folder for a different snapshot count")
    env, p = new_world()
    found = []
    histories = json.loads((folder / "inputs/top-histories.json").read_bytes())
    (folder / "episodes").mkdir(exist_ok=True)
    tasks = (
        (
            folder,
            i,
            histories[i // 6] if i % 6 == 0 and i // 6 < len(histories) else None,
        )
        for i in range(target // 4 + 20)
    )
    seed_splits = {}
    episode = 0
    for seed, source, item, data, prefix in pool.map(sample_episode, tasks):
        if len(found) >= target:
            break
        episode += 1
        if not data:
            continue
        fold = seed_for("spatial-split", seed) % 10
        split = "train" if fold < 6 else "val" if fold < 8 else "test"
        if seed in seed_splits:
            raise ValueError("reused episode")
        seed_splits[seed] = split
        top = next((i for i, f in enumerate(data) if f["max_kind"] == p.K - 1), None)
        choices = [
            (len(data) // 8, "early"),
            (len(data) // 2, "middle"),
            (min(range(len(data)), key=lambda i: data[i]["clearance"]), "danger"),
            (len(data) * 3 // 4, "late"),
        ]
        if top is not None:
            choices.extend([(top, "top"), ((top + len(data)) // 2, "after_top")])
        visited = set()
        for i, phase in choices:
            if i in visited or len(found) == target:
                continue
            visited.add(i)
            frame = data[i]
            found.append(
                frame
                | dict(
                    index=len(found),
                    episode_seed=seed,
                    source=source,
                    split=split,
                    phase=phase,
                    prefix=prefix[: frame["turn"]],
                    origin_job=item["job"] if item else None,
                )
            )
        if episode % 5 == 0:
            write_json(
                folder / "collection-progress.json",
                dict(episodes=episode, count=len(found)),
            )
            print("collected", len(found), "snapshots", flush=True)
    if len(found) != target:
        raise ValueError("too few viable snapshots")
    write_json(path, found)
    return found


def restore(row):
    env, p = new_world()
    ob, _ = env.reset(row["episode_seed"])
    for a in row["prefix"]:
        ob, *_ = step(env, a)
    if (
        env.state_hash() != row["state_hash"]
        or env.score != row["score"]
        or not env.can_drop()
    ):
        raise ValueError("snapshot differs from original episode")
    return env, p, ob


def rollout(row, policy, stream, env, p, ob, actor=None, forced=None):
    """No search chooses an action from the realized future stream."""
    index = row["index"]
    env.reseed_future(seed_for("spatial-future-v1", index, stream))
    score = clears = ticks = 0
    high = row["max_kind"]
    start = {obj[0]: obj[1:] for obj in row["objects"]}
    merged, moved, pairs, tokens = set(), set(), [], []
    outcomes = []
    actions = []
    term = trunc = False
    prev = {}
    for n in range(1, max(HORIZONS) + 1):
        if not (term or trunc):
            if n == 1 and forced is not None:
                a = forced
            elif policy == "ppo":
                a = actor_move(actor, ob)
            elif policy == "score-greedy":
                a = score_greedy(
                    env, ob, p, seed_for("spatial-probe", index, stream, n)
                )
            else:
                raise ValueError(policy)
            tokens.append(int(ob["global"][: p.S].argmax()))
            actions.append(a)
            ob, r, term, trunc, info = step(env, a)
            score += r
            ticks += info["physics_ticks"]
            for m in info["merge_events"]:
                clears += is_double(m, p)
                if m["result_type"] is not None:
                    high = max(high, m["result_type"])
                merged.update((m["first"], m["second"]))
                if m["first"] in start and m["second"] in start:
                    pairs.append(sorted((m["first"], m["second"])))
                parent_depth = max(prev.get(m[k], 0) for k in ("first", "second"))
                if m["result_id"] is not None:
                    prev[m["result_id"]] = 1 + parent_depth
            if n <= 5:
                for o in env.frame_state()["objects"]:
                    if o["id"] in start:
                        k, x, y = start[o["id"]]
                        if (o["x"] - x) ** 2 + (o["y"] - y) ** 2 >= p.radii[k] ** 2:
                            moved.add(o["id"])
        if n in HORIZONS or forced is not None and n == 1:
            result = dict(
                horizon=n,
                score=score,
                survived=not (term or trunc),
                censored=trunc,
                high_gain=high - row["max_kind"],
                clears=clears,
                drops=len(actions),
                ticks=ticks,
                longest_chain=max(prev.values(), default=0),
            )
            if n == 5:
                result.update(
                    merged=sorted(merged), moved=sorted(moved), pairs=pairs.copy()
                )
            outcomes.append(result)
        if forced is not None and n == 20:
            break
    if env.score != row["score"] + score:
        raise ValueError("raw delta mismatch")
    return dict(stream=stream, actions=actions, tokens=tokens, outcomes=outcomes)


def trial(task):
    folder, row, policy, source_hash = task
    path = folder / policy / f"{row['index']:04}.json"
    if path.is_file():
        saved = json.loads(path.read_bytes())
        if saved["source"] != source_hash or saved["snapshot"] != row["state_hash"]:
            raise ValueError("stale continuation")
        return row["index"], 0
    t = time.perf_counter()
    world, p, ob = restore(row)
    snapshot = world.snapshot("exact")
    actor = legacy(folder / "inputs/legacy.pt") if policy == "ppo" else None
    samples = []
    for stream in range(STREAMS):
        if stream:
            world.restore(snapshot)
        samples.append(rollout(row, policy, stream, world, p, ob, actor))
    elapsed = time.perf_counter() - t
    write_json(
        path,
        dict(
            source=source_hash,
            snapshot=row["state_hash"],
            samples=samples,
            elapsed_s=elapsed,
            rss=psutil.Process().memory_info().rss,
        ),
    )
    return row["index"], elapsed


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("phase", choices=["collect", "ppo", "score-greedy"])
    arg.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    arg.add_argument("--count", type=int, default=1000)
    arg.add_argument("--start", type=int, default=0)
    arg.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = arg.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    folder = args.folder
    from merge_sim import build_info

    contract = dict(
        version="spatial-futures-v1",
        native=build_info(),
        source_code=digest(Path(__file__)),
        profile=digest(CLASSIC),
        actor=LEGACY,
        streams=STREAMS,
        hold_ticks=HOLD,
        horizons=list(HORIZONS),
        histories=digest(folder / "inputs/top-histories.json"),
    )
    if args.phase == "collect":
        with workers(args.workers, force=True) as pool:
            data = collect(folder, args.count, pool)
        write_json(
            folder / "source-manifest.json",
            dict(
                **contract,
                commit=revision(),
                platform=platform.platform(),
                episodes=len(set(r["episode_seed"] for r in data)),
                phases=dict(Counter(r["phase"] for r in data)),
                sources=dict(Counter(r["source"] for r in data)),
                snapshots=digest(folder / "snapshots.json"),
            ),
        )
        return
    saved = json.loads((folder / "source-manifest.json").read_bytes())
    if not all(saved[k] == v for k, v in contract.items()) or saved[
        "snapshots"
    ] != digest(folder / "snapshots.json"):
        raise ValueError("source manifest mismatch")
    rows = json.loads((folder / "snapshots.json").read_bytes())[
        args.start : args.start + args.count
    ]
    (folder / args.phase).mkdir(exist_ok=True)
    tasks = ((folder, row, args.phase, digest_obj(contract)) for row in rows)
    started = time.monotonic()
    with workers(args.workers, force=True) as pool:
        for i, (index, seconds) in enumerate(
            bounded(pool, trial, tasks, args.workers), 1
        ):
            if i % 10 == 0 or i == len(rows) or i == 1:
                print(
                    args.phase,
                    i,
                    "of",
                    len(rows),
                    "wall",
                    round(time.monotonic() - started, 1),
                    "last",
                    index,
                    round(seconds, 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
