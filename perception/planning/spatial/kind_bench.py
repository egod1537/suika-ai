"""Paired order-of-expectation diagnostic at the fixed public NEXT budget.

All branches are verified against the earlier complete 16+4*12 measurement.
Only the first action is committed for the paired eight-stream PPO comparison.
The recorded second replies are conditional plans, never future RNG inputs.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers
from planning.state import seed_for

from .compare_next import aggregate_rollouts, effect, matches
from .conditional_value import decide, revalue, tail_table
from .futures import HOLD, STREAMS, legacy, new_world, restore, rollout, step
from .interval_bench import plan, verify
from .next_bench import RUN, read
from .next_search import BEAM, BUDGET, CHILDREN, WIDTH, rank
from .search import DEFAULT, SCALE, potential


def evaluate(board, stats):
    if board["split"] == "test" or stats["hold"] != HOLD or stats["reply_hold"] != HOLD:
        raise ValueError("expected development roots and fixed delay")
    w, p, ob = restore(board)
    rows = stats["probes"]
    candidates = sorted([q for q in rows if q["replies"]], key=lambda q: -q["first"])
    calls = WIDTH + len(candidates) * CHILDREN
    if (
        len(rows) != WIDTH
        or calls != stats["calls"]
        or calls > BUDGET
        or len(candidates) > BEAM
        or stats["reply_width"] != CHILDREN
    ):
        raise ValueError("different search budget")
    before = stats["action"]
    if not candidates and not all(q["terminal"] for q in rows):
        raise ValueError("missing reachable branches")
    prior = w.snapshot("exact")
    env, _ = new_world()
    danger = w.frame_state()["danger_line"]
    start = potential(ob, p, danger, DEFAULT)
    chance = seed_for("spatial-chance", seed_for("spatial-branch", board["index"]))
    options = []
    spent = 0.0
    for first in candidates:
        env.restore(prior)
        env.reseed_future(chance)
        child, g, term, cut, _ = step(env, first["action"])
        if (
            term
            or cut
            or g != first["first_raw"]
            or int(child["global"][: p.S].argmax()) != board["next"]
        ):
            raise ValueError("changed first drop")
        parent = env.snapshot("exact")
        leaves = []
        raw = []
        dead = []
        for pick in first["replies"]:
            env.restore(parent)
            leaf, added, terminal, cut, _ = step(env, pick["action"])
            if cut or added != pick["raw"] or terminal != pick["terminal"]:
                raise ValueError("changed reply")
            leaves.append(leaf)
            raw.append(g + added)
            dead.append(terminal)
        ts = time.perf_counter()
        tails = tail_table(leaves, p, danger, DEFAULT)
        matrix = rank(
            np.asarray(raw)[:, None],
            np.asarray(dead)[:, None],
            tails,
            start,
            DEFAULT.potential_scale,
        )
        options.append(revalue(first, matrix, p.spawn))
        spent += time.perf_counter() - ts
    if w.state_hash() != board["state_hash"]:
        raise ValueError("changed original")
    choice = decide(candidates, options, before)["action"] if candidates else before
    return (
        dict(
            action=choice,
            offers=options,
            calls=calls,
            tail_s=spent,
            spawn=list(p.spawn),
        ),
        w,
        p,
        ob,
        prior,
    )


def trial(task):
    folder, r, sig, signature, revision = task
    i = r["index"]
    src = folder / "interval-bank" / f"{i:04}.json"
    stats = read(src)
    original = verify(folder, r, stats, sig, signature)
    a = original["actions"]["next1"]
    games = read(folder / RUN / f"branch-{i:04}.json")["results"] | stats["rollouts"]
    identity = digest_obj([revision, digest(src), i, r["state_hash"]])
    out = folder / "kind-bank" / src.name
    if not out.exists():
        result, w, p, ob, snapshot = evaluate(r, stats["stats"]["next1"])
        b = result["action"]
        extra = None
        if str(b) not in games:
            extra = []
            actor = legacy(folder / "inputs/legacy.pt")
            for stream in range(STREAMS):
                w.restore(snapshot)
                extra.append(rollout(r, "ppo", stream, w, p, ob, actor, b))
        data = dict(identity=identity, choice=result, extra=extra)
        write_json(out, dict(**data, sha=digest_obj(data)))
    item = read(out)
    if item.pop("sha") != digest_obj(item) or item["identity"] != identity:
        raise ValueError("changed conditional comparison")
    choice = item["choice"]
    b = choice["action"]
    if item["extra"] is not None:
        if str(b) in games:
            raise ValueError("replaced existing sample")
        games[str(b)] = item["extra"]
    for stream in range(STREAMS):
        matches([group[stream]["tokens"] for group in games.values()])
    return dict(
        index=i,
        episode=r["episode_seed"],
        phase=r["phase"],
        actions=dict(base=a, conditional=b),
        values={
            k: aggregate_rollouts(games[str(v)], v)
            for k, v in [("base", a), ("conditional", b)]
        },
        **choice,
    )


def summarize(rows):
    offers = [q for r in rows for q in r["offers"]]
    winners = [
        q for r in rows for q in r["offers"] if q["action"] == r["actions"]["base"]
    ]
    if (
        not rows
        or len({r["index"] for r in rows}) != len(rows)
        or len(winners) != sum(bool(r["offers"]) for r in rows)
        or not offers
        or any(q["premium"] < 0 for q in offers)
    ):
        raise ValueError("invalid conditional records")

    def stats(data):
        return dict(
            branches=len(data),
            positive=sum(q["premium"] > 0 for q in data),
            mean_raw_equivalent=SCALE * float(np.mean([q["premium"] for q in data])),
            max_raw_equivalent=SCALE * max(q["premium"] for q in data),
            conditional_probability=float(
                np.mean([q["conditional_probability"] for q in data])
            ),
        )

    return dict(
        roots=len(rows),
        games=len({r["episode"] for r in rows}),
        streams=STREAMS,
        planned_per_method=sum(r["calls"] for r in rows),
        physical_replay_calls=len(offers) * (1 + CHILDREN),
        evaluated_leaf_kinds=len(offers) * CHILDREN * 5,
        postprocess_s=sum(r["tail_s"] for r in rows),
        all_children=stats(offers),
        initial_winners=stats(winners),
        root_effect=effect(rows, "base", "conditional"),
        changed=[
            r["index"]
            for r in rows
            if r["actions"]["base"] != r["actions"]["conditional"]
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    args = ap.parse_args()
    folder = args.folder
    sig, signature = plan(folder)
    revision = {
        k: digest(Path(__file__).with_name(k + ".py"))
        for k in ("kind_bench", "conditional_value", "next_search", "batch")
    }
    bank = read(folder / "snapshots.json")
    if not 1 <= args.count <= len(bank):
        raise ValueError("incomplete bank")
    jobs = [
        (folder, r, sig, signature, revision)
        for r in bank[: args.count]
        if r["split"] != "test"
    ]
    (folder / "kind-bank").mkdir(exist_ok=True)
    result = []
    t = time.monotonic()
    with workers(args.workers, force=True) as pool:
        for n, q in enumerate(bounded(pool, trial, jobs, args.workers), 1):
            result.append(q)
            if n == 1 or n % 20 == 0:
                print(n, len(jobs), q["index"], round(time.monotonic() - t), flush=True)
    result.sort(key=lambda r: r["index"])
    report = summarize(result)
    write_json(
        folder / f"kind-{args.count}.json",
        dict(summary=report, rows=result, revision=revision),
    )
    print(report["initial_winners"], report["root_effect"]["disagree"])


if __name__ == "__main__":
    main()
