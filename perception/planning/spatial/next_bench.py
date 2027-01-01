"""Resumable side study with a separate directory and unmodified G0/G1 traces."""

import argparse
import json
import os
import time
from pathlib import Path

import psutil

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import revision
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.parallel import bounded, workers
from planning.state import seed_for

from .compare_search import check
from .futures import STREAMS, legacy, new_world, restore, rollout, step
from .next_search import BEAM, BUDGET, CHILDREN, PRIOR, WIDTH, search_next
from .safe_audit import paired_delta, safe_actions
from .search import DEFAULT, greedy

ARMS = ("g0_safe", "g1_safe", "next0", "next1")
RUN = "next-v1"


def read(path):
    return json.loads(path.read_bytes())


def setup(folder):
    root = folder / RUN
    root.mkdir(exist_ok=True)
    old = read(folder / "branches/manifest.json")
    games = read(folder / "search-games/manifest.json")
    if (
        old["signature"] != digest_obj(old["spec"])
        or old["spec"] != games["spec"]
        or old["signature"] != games["signature"]
        or old["spec"]["settings"] != DEFAULT.as_dict()
        or old["spec"]["g_width"] != BUDGET
        or old["spec"]["source"] != digest(folder / "snapshots.json")
        or old["spec"]["actor"] != digest(folder / "inputs/legacy.pt")
    ):
        raise ValueError("inconsistent original inputs")
    spec = dict(
        run=RUN,
        base=old["signature"],
        beam=BEAM,
        width=WIDTH,
        children=CHILDREN,
        first_weight=PRIOR,
        comparison="play first move and replan",
        chance="integrate five public spawn types",
        budget=BUDGET,
        hold=16,
        planner_seed="spatial-planning-v1",
        branch_seed="spatial-branch",
        split="exclude test",
        streams=STREAMS,
        code={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("safe_audit", "next_search", "next_bench", "search", "futures")
        },
    )
    signature = digest_obj(spec)
    path = root / "manifest.json"
    if not path.exists():
        write_json(path, dict(spec=spec, signature=signature, commit=revision()))
    if read(path)["spec"] != spec or read(path)["signature"] != signature:
        raise ValueError("new methods require a new evidence folder")
    return signature, old


def safe_step(env, p, plan, arm):
    q = greedy(env, p, plan)
    choice = safe_actions(q)
    return choice[arm], {
        k: v for k, v in q.items() if k not in ("options", "raw", "e", "terminal")
    } | choice


def game(task):
    folder, arm, i, signature, source = task
    path = folder / RUN / f"{arm}-{i:03}.json"
    if path.exists():
        q = read(path)
        if q["contract"] != signature or q["arm"] != arm or q["episode"] != i:
            raise ValueError("unmatched trial")
        return arm, i, q["score"]
    base = None
    if arm.endswith("_safe"):
        base = check(folder, arm[:2], i, source["spec"], source["signature"])
        if not base["terminal"]:
            raise ValueError("expected capped variant to be handled separately")
    t0 = time.perf_counter()
    env, p = new_world()
    seed = seed_for("spatial-search-game-v1", i)
    ob, _ = env.reset(seed)
    actions, tokens, stats, created, removed = [], [], [], [], []
    ticks = 0
    for n in range(200000):
        if os.name == "nt" and n == 0:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        plan = seed_for("spatial-planning-v1", i, n)
        tokens.append(int(ob["global"][: p.S].argmax()))
        if base is None:
            action, log = search_next(env, p, plan, enabled=arm == "next1")
        elif n < base["drops"] - 1:
            # Argmax over survivors is unchanged on a nonterminal winning move.
            # Replay the already verified original action until its final decision.
            action, log = base["actions"][n], base["stats"][n] | dict(reused=True)
            if log[arm[:2]] != action:
                raise ValueError("invalid cached choice")
        else:
            action, log = safe_step(env, p, plan, arm)
            if n == base["drops"] - 1 and (
                log[arm[:2]] != base["actions"][n] or not log[arm[:2] + "_terminal"]
            ):
                raise ValueError("unreproducible original terminal move")
        if not ob["action_mask"][action]:
            raise ValueError("illegal move")
        actions.append(action)
        stats.append(log)
        ob, _, term, trunc, info = step(env, action)
        ticks += info["physics_ticks"]
        if log.get("reused") and (term or trunc):
            raise ValueError("premature end while replaying live prefix")
        for event in info["merge_events"]:
            if event["result_type"] == p.K - 1:
                created.append(n + 1)
            if is_double(event, p):
                removed.append(n + 1)
        if term or trunc:
            break
        if (n + 1) % 25 == 0:
            write_json(
                path.with_suffix(".progress"),
                dict(drops=n + 1, elapsed=time.perf_counter() - t0, score=env.score),
            )
    if base is not None and tokens[: base["drops"]] != base["tokens"]:
        raise ValueError("changed game sequence")
    data = dict(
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
        censored=bool(trunc or not term),
        top=bool(created),
        created=created,
        clears=len(removed),
        removed=removed,
        survived_after={
            str(h): [
                (
                    None
                    if not term and n + h > len(actions)
                    else n + h < len(actions) or (n + h == len(actions) and not term)
                )
                for n in removed
            ]
            for h in (2, 10)
        },
        reused=0 if base is None else base["drops"] - 1,
        original_sha256=base["sha256"] if base is not None else None,
        elapsed=time.perf_counter() - t0,
        rss=psutil.Process().memory_info().rss,
    )
    write_json(path, data)
    path.with_suffix(".progress").unlink(missing_ok=True)
    return arm, i, env.score


def probe(task):
    folder, row, sig, source = task
    i = row["index"]
    if row["split"] == "test":
        raise ValueError("development bank only")
    path = folder / RUN / f"branch-{i:04}.json"
    if path.exists():
        item = read(path)
        if item["contract"] != sig or item["snapshot"] != row["state_hash"]:
            raise ValueError("unmatched root")
        return i
    saved = folder / "branches" / f"{i:04}.json"
    base = read(saved)
    if (
        base["contract"] != source["signature"]
        or base["snapshot"] != row["state_hash"]
        or base["trial"]["calls"] != BUDGET
    ):
        raise ValueError("stale original branch")
    paired_delta(base, STREAMS)
    trace = safe_actions(base["trial"])
    world, p, ob = restore(row)
    plan = seed_for("spatial-branch", i)
    arms = ("g0", "g1", *ARMS)
    actions = {k: trace[k] for k in arms[:4]}
    stats = {}
    for k in ARMS[2:]:
        actions[k], stats[k] = search_next(world, p, plan, enabled=k == "next1")
    snap = world.snapshot("exact")
    actor = legacy(folder / "inputs/legacy.pt")
    existing = {actions[k]: v for k, v in base["outcomes"].items()}
    results = {}
    for a in sorted(set(actions.values())):
        samples = existing.get(a, [])
        if not samples:
            for stream in range(STREAMS):
                world.restore(snap)
                samples.append(rollout(row, "ppo", stream, world, p, ob, actor, a))
        for group in results.values():
            for u, v in zip(samples, group, strict=True):
                x, y = u["tokens"], v["tokens"]
                if x[: len(y)] != y[: len(x)] or u["stream"] != v["stream"]:
                    raise ValueError("unpaired branch tokens")
        results[str(a)] = samples
    write_json(
        path,
        dict(
            index=i,
            episode=row["episode_seed"],
            snapshot=row["state_hash"],
            phase=row["phase"],
            contract=sig,
            base_sha256=digest(saved),
            actions=actions,
            stats=stats,
            results=results,
        ),
    )
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["games", "branches"])
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    a = ap.parse_args()
    if a.start < 0 or a.count < 1 or len(set(a.arms)) != len(a.arms):
        raise ValueError("bad search range")
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sig, old = setup(a.folder)
    rows = read(a.folder / "snapshots.json")
    if a.stage == "branches":
        if a.start + a.count > len(rows):
            raise ValueError("bank too short")
        tasks = [
            (a.folder, r, sig, old)
            for r in rows[a.start : a.start + a.count]
            if r["split"] != "test"
        ]
        run = probe
    else:
        tasks = [
            (a.folder, arm, i, sig, old)
            for i in range(a.start, a.start + a.count)
            for arm in a.arms
        ]
        run = game
    t = time.monotonic()
    with workers(a.workers, force=True) as pool:
        for n, result in enumerate(bounded(pool, run, tasks, a.workers), 1):
            if run is game or n == 1 or n % 5 == 0 or n == len(tasks):
                print(n, len(tasks), result, round(time.monotonic() - t), flush=True)


if __name__ == "__main__":
    main()
