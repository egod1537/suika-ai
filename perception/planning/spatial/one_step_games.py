"""Replan the 16-action one-drop controls on the same whole-game seeds as NEXT.

This supplementary comparison reuses the public proposal algorithm but makes
exactly 16 calls per decision. It never generates replies. Check the original
beam leader on every common board including the first decision that diverges.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.state import same, seed_for

from .compare_next import matches, verify_game
from .futures import new_world, step
from .next_bench import read, setup
from .next_search import (
    DEFAULT,
    WIDTH,
    potential,
    proposals,
    rank,
    survivors,
    tail_values,
)

N = 8
FOLDER = "one-step-games"
ARMS = ("one0", "one1")


def decide(world, p, seed, enabled):
    from merge_sim import Simulator

    t = time.perf_counter()
    state = world.state_hash()
    ob = world.observe()
    line = world.frame_state()["danger_line"]
    start = potential(ob, p, line, DEFAULT) if enabled else 0.0
    actions = proposals(world, ob, p, WIDTH, seed)
    if len(set(actions)) != len(actions) or len(actions) != WIDTH:
        raise ValueError("changed action width")
    clone = Simulator(CLASSIC)
    snap = world.snapshot("exact")
    boards, raw, end = [], [], []
    restore_s = physics_s = 0.0
    ticks = 0
    for a in actions:
        u = time.perf_counter()
        clone.restore(snap)
        clone.reseed_future(seed_for("spatial-chance", seed))
        restore_s += time.perf_counter() - u
        u = time.perf_counter()
        after, r, term, cut, info = step(clone, a)
        physics_s += time.perf_counter() - u
        ticks += info["physics_ticks"]
        boards.append(after)
        raw.append(r)
        end.append(bool(term or cut))
    u = time.perf_counter()
    tail = tail_values(boards, p, line, 1, DEFAULT) if enabled else np.zeros(WIDTH)
    values = rank(raw, end, tail, start, DEFAULT.potential_scale if enabled else 0.0)
    # The first survivor cannot be pruned by a later duplicate.
    j = survivors(values, end, actions, 1)[0]
    evaluation = time.perf_counter() - u
    if not same(ob, world.observe()) or state != world.state_hash():
        raise ValueError("planning changed the board")
    return dict(
        action=actions[j],
        first=float(values[j]),
        first_raw=raw[j],
        terminal=end[j],
        simulations=WIDTH,
        calls=WIDTH,
        ticks=ticks,
        nodes=WIDTH + 1,
        clones=1,
        restore_s=restore_s,
        physics_s=physics_s,
        eval_s=evaluation,
        elapsed_s=time.perf_counter() - t,
    )


def common(first, full):
    matches([first["tokens"], full["tokens"]])
    if first["seed"] != full["seed"]:
        raise ValueError("different initial seeds")
    if not first["actions"] or not full["actions"]:
        raise ValueError("empty trajectory")
    for n, (a, b) in enumerate(zip(first["actions"], full["actions"]), 1):
        actual = first["stats"][n - 1]
        logged = full["stats"][n - 1]["branches"][0]
        if (
            a != actual["action"]
            or any(actual[k] != logged[k] for k in ("action", "first_raw", "terminal"))
            or not np.isclose(actual["first"], logged["first"], atol=1e-12, rtol=0)
        ):
            raise ValueError("different one-step rule on shared board")
        if a != b:
            return n
    if first["actions"] != full["actions"] or any(
        first[k] != full[k] for k in ("score", "ticks", "top", "clears", "terminal")
    ):
        raise ValueError("identical actions changed results")
    return None


def play(arm, i, signature, path):
    t = time.perf_counter()
    env, p = new_world()
    seed = seed_for("spatial-search-game-v1", i)
    ob, _ = env.reset(seed)
    actions, tokens, stats = [], [], []
    ticks = 0
    clears = 0
    top = False
    for n in range(200000):
        plan = seed_for("spatial-planning-v1", i, n)
        item = decide(env, p, plan, arm == "one1")
        a = item["action"]
        if not ob["action_mask"][a]:
            raise ValueError("illegal proposal")
        actions.append(a)
        tokens.append(int(ob["global"][: p.S].argmax()))
        stats.append(item)
        ob, r, term, cut, info = step(env, a)
        if item["first_raw"] != r or item["terminal"] != bool(term or cut):
            raise ValueError("unmatched realized first step")
        ticks += info["physics_ticks"]
        for e in info["merge_events"]:
            top |= e["result_type"] == p.K - 1
            clears += int(is_double(e, p))
        if term or cut:
            break
        if (n + 1) % 50 == 0:
            write_json(
                path.with_suffix(".progress"), dict(drops=n + 1, score=env.score)
            )
    return dict(
        arm=arm,
        episode=i,
        contract=signature,
        seed=seed,
        score=env.score,
        drops=len(actions),
        ticks=ticks,
        actions=actions,
        tokens=tokens,
        stats=stats,
        terminal=bool(term),
        censored=not term,
        top=bool(top),
        clears=clears,
        elapsed=time.perf_counter() - t,
        rss=psutil.Process().memory_info().rss,
    )


def signature(sig):
    return digest_obj([sig, digest(Path(__file__)), ARMS, N])


def obtain(folder, arm, i, sig, old, *, write=False):
    if arm not in ARMS or i not in range(N):
        raise ValueError("unplanned comparison")
    base = verify_game(folder, "next" + arm[-1], i, sig, old)
    path = folder / FOLDER / f"{arm}-{i:03}.json"
    tag = signature(sig)
    if not path.is_file() and write:
        g = play(arm, i, tag, path)
        common(g, base)
        write_json(path, dict(data=g, sha=digest_obj(g)))
        path.with_suffix(".progress").unlink(missing_ok=True)
    item = read(path)
    row = item["data"]
    if (
        digest_obj(row) != item["sha"]
        or row["contract"] != tag
        or row["arm"] != arm
        or row["episode"] != i
        or row["terminal"] == row["censored"]
        or not len(row["actions"])
        == len(row["tokens"])
        == len(row["stats"])
        == row["drops"]
        or any(
            b["calls"] != WIDTH or b["simulations"] != WIDTH or b["action"] != a
            for a, b in zip(row["actions"], row["stats"], strict=True)
        )
    ):
        raise ValueError("unexpected control record")
    return row | dict(sha256=digest(path), diverged_at=common(row, base))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=N)
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= N:
        raise ValueError("out of range")
    sig, old = setup(args.folder)
    (args.folder / FOLDER).mkdir(exist_ok=True)
    for i in range(args.start, args.stop):
        for arm in ARMS:
            q = obtain(args.folder, arm, i, sig, old, write=True)
            print(
                arm,
                i,
                q["diverged_at"],
                q["score"],
                q["drops"],
                round(q["elapsed"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
