"""Paired NEXT reservation experiment, separate from the seven first-action arms.

Use the recorded beam unchanged and share identical transitions. Each side
chooses from 12 replies, at most 16+4*12 calls. A sampled failure never
constitutes proof of an unavoidable loss. Only the first move is forced on
the eight common follow-up streams. Exclude every held-out board.
"""

import argparse
from collections import Counter
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers
from planning.state import seed_for

from .compare_next import aggregate_rollouts, effect, matches
from .futures import STREAMS, legacy, new_world, restore, rollout, step
from .interval_bench import plan, verify
from .next_bench import RUN, read
from .next_search import BUDGET, CHILDREN, PRIOR, WIDTH, rank, select, tail_values
from .reply_proposals import reply_sets, status
from .search import DEFAULT, potential

TREATMENTS = ("next1", "interval")


def choose(first, replies):
    if len(replies) != CHILDREN or len({r["action"] for r in replies}) != CHILDREN:
        raise ValueError("different reply budget")
    live = [r for r in replies if not r["terminal"]]
    choice = max(live or replies, key=lambda q: q["value"])
    return dict(
        action=first["action"],
        second=choice["action"],
        live_replies=len(live),
        value=PRIOR * first["first"] + (1 - PRIOR) * choice["value"],
        gain=first["first_raw"] + choice["raw"],
    )


def optimize(records, replacements, chosen):
    # The recorded branch list is in original first-probe order. The old
    # shortlist was sorted by first score with stable tie breaking.
    use = sorted((q for q in records if q["replies"]), key=lambda r: -r["first"])
    if not records or len({q["action"] for q in records}) != len(records):
        raise ValueError("empty or repeated root")
    if not use:
        if not all(q["terminal"] for q in records) or chosen not in {
            q["action"] for q in records
        }:
            raise ValueError("empty beam at a live first move")
        return dict(action=chosen, second=None, live_replies=0, calls=WIDTH)
    base = select([choose(q, q["replies"]) for q in use])
    if base["action"] != chosen:
        raise ValueError("original winner changed")
    variant = select([choose(q, replacements[q["action"]]["replies"]) for q in use])
    calls = WIDTH + len(use) * CHILDREN
    if calls > BUDGET:
        raise ValueError("exceeded search budget")
    return variant | dict(calls=calls)


def evaluate(board, arms):
    world, p, ob = restore(board)
    if board["split"] == "test" or p.actions != 512:
        raise ValueError("development only")
    plan_seed = seed_for("spatial-branch", board["index"])
    root = world.snapshot("exact")
    danger = world.frame_state()["danger_line"]
    start = potential(ob, p, danger, DEFAULT)
    env, _ = new_world()
    updates = {}
    for stats in arms.values():
        for first in stats["probes"]:
            if not first["replies"]:
                continue
            a = first["action"]
            if a in updates:
                if updates[a]["original"] != first["replies"]:
                    raise ValueError("inconsistent shared transition")
                continue
            env.restore(root)
            env.reseed_future(seed_for("spatial-chance", plan_seed))
            child, g, dead, cut, _ = step(env, a)
            if (
                dead
                or cut
                or g != first["first_raw"]
                or int(child["global"][: p.S].argmax()) != board["next"]
            ):
                raise ValueError("different child")
            child["global"][p.S : 2 * p.S] = 0
            sets = reply_sets(world, child, p, seed_for("next-tie", plan_seed, a))
            if sets["orig"] != [r["action"] for r in first["replies"]]:
                raise ValueError("different baseline proposals")
            node = env.snapshot("exact")
            cache = {r["action"]: r | dict(cut=False) for r in first["replies"]}
            replacements = sorted(set(sets["interval"]) - set(cache))
            if len(replacements) > 4:
                raise ValueError("reservation exceeded")
            for b in replacements:
                env.restore(node)
                leaf, add, term, trunc, info = step(env, b)
                if trunc:
                    raise ValueError("censored second move")
                tail = tail_values([leaf], p, danger, 2, DEFAULT)
                value = float(
                    rank([g + add], [term], tail, start, DEFAULT.potential_scale)[0]
                )
                cache[b] = dict(
                    action=b,
                    raw=add,
                    terminal=bool(term),
                    cut=False,
                    value=value,
                    chain=[q["input_type"] for q in info["merge_events"]],
                )
            outcomes = {
                k: status({b: cache[b] for b in sets[k]}, range(512))
                for k in ("orig", "interval")
            }
            updates[a] = dict(
                original=first["replies"],
                replies=[cache[b] for b in sets["interval"]],
                stats=outcomes,
                new=len(replacements),
            )
    if world.state_hash() != board["state_hash"]:
        raise ValueError("mutated world")
    return updates, world, p, ob, root


def review_beam(arm, stats, updates):
    children = [q for q in stats["probes"] if q["replies"]]
    if any(q["replies"] != updates[q["action"]]["original"] for q in children):
        raise ValueError("recorded replies changed")
    chosen = optimize(stats["probes"], updates, stats["action"])
    if chosen["calls"] != stats["calls"]:
        raise ValueError("mismatched effort")
    counts = Counter(
        children=len(children),
        both_live=0,
        better=0,
        worse=0,
        sampled_empty=0,
        newly_live=0,
        lost=0,
        same_sets=0,
        replacements=0,
    )
    for item in children:
        q = updates[item["action"]]
        a, b = q["stats"]["orig"], q["stats"]["interval"]
        counts.update(
            same_sets=int(q["new"] == 0),
            replacements=q["new"],
            sampled_empty=int(not a["live"]),
            newly_live=int(not a["live"] and bool(b["live"])),
            lost=int(bool(a["live"]) and not b["live"]),
        )
        if a["live"] and b["live"]:
            counts.update(
                both_live=1,
                better=int(b["best"] > a["best"]),
                worse=int(b["best"] < a["best"]),
            )
    counts.update(
        root_newly_live=int(
            not any(q["live_replies"] for q in children)
            and bool(chosen["live_replies"])
        ),
        root_lost=int(
            any(q["live_replies"] for q in children) and not chosen["live_replies"]
        ),
    )
    return dict(arm=arm, choice=chosen, counts=dict(counts))


def run(task):
    folder, board, sig, signature, tag = task
    i = board["index"]
    prior = folder / "interval-bank" / f"{i:04d}.json"
    item = read(prior)
    baseline = verify(folder, board, item, sig, signature)
    base = read(folder / RUN / f"branch-{i:04d}.json")
    data = base["results"] | item["rollouts"]
    dest = folder / "reply-bank" / f"{i:04d}.json"
    identity = digest_obj([tag, digest(prior), board["state_hash"], i])
    active = {arm: item["stats"][arm] for arm in TREATMENTS}
    if not dest.exists():
        options, env, p, ob, root = evaluate(board, active)
        more = {}
        for name, stats in active.items():
            a = review_beam(name, stats, options)["choice"]["action"]
            if str(a) in data or str(a) in more:
                continue
            actor = legacy(folder / "inputs/legacy.pt")
            more[str(a)] = []
            for stream in range(STREAMS):
                env.restore(root)
                more[str(a)].append(rollout(board, "ppo", stream, env, p, ob, actor, a))
        block = dict(
            identity=identity,
            labels={str(a): r for a, r in options.items()},
            rollouts=more,
        )
        write_json(dest, dict(**block, sha=digest_obj(block)))
    saved = read(dest)
    if saved.pop("sha") != digest_obj(saved) or saved["identity"] != identity:
        raise ValueError("stale reply result")
    updates = {int(k): v for k, v in saved["labels"].items()}
    more = saved["rollouts"]
    if set(data) & set(more):
        raise ValueError("replaced cached labels")
    complete = data | more
    for j in range(STREAMS):
        matches([g[j]["tokens"] for g in complete.values()])
    result = dict(
        index=i,
        episode=board["episode_seed"],
        phase=board["phase"],
        actions={},
        values={},
        counts={},
    )
    for name, stats in active.items():
        alt = name + "_r"
        decision = review_beam(name, stats, updates)
        a = decision["choice"]["action"]
        result["actions"].update({name: baseline["actions"][name], alt: a})
        result["counts"][name] = decision["counts"]
        for arm in (name, alt):
            b = result["actions"][arm]
            result["values"][arm] = aggregate_rollouts(complete[str(b)], b)
    if set(more) != set(map(str, result["actions"].values())) - set(data):
        raise ValueError("unexpected continuation")
    return result


def report(rows):
    if not rows or len({q["index"] for q in rows}) != len(rows):
        raise ValueError("empty or duplicated sample")
    out = {}
    for arm in TREATMENTS:
        counts = Counter()
        for row in rows:
            counts.update(row["counts"][arm])
        out[arm] = dict(counts=dict(counts), effect=effect(rows, arm, arm + "_r"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    args = ap.parse_args()
    folder = args.folder
    sig, signature = plan(folder)
    tag = digest_obj(
        [
            signature,
            digest(Path(__file__)),
            digest(Path(__file__).with_name("reply_proposals.py")),
        ]
    )
    bank = read(folder / "snapshots.json")
    if not 0 < args.count <= len(bank) or any(
        row["index"] != i for i, row in enumerate(bank)
    ):
        raise ValueError("invalid root sample")
    tasks = [
        (folder, row, sig, signature, tag)
        for row in bank[: args.count]
        if row["split"] != "test"
    ]
    if any(
        not (folder / "interval-bank" / f"{r['index']:04d}.json").exists()
        for _, r, *_ in tasks
    ):
        raise ValueError("first-action comparison must finish first")
    (folder / "reply-bank").mkdir(exist_ok=True)
    data = []
    with workers(args.workers, force=True) as pool:
        for q in bounded(pool, run, tasks, args.workers):
            data.append(q)
            if len(data) % 25 == 0:
                print(len(data), len(tasks), flush=True)
    data.sort(key=lambda q: q["index"])
    result = report(data)
    write_json(
        folder / f"reply-effects-{args.count}.json",
        dict(contract=tag, summary=result, rows=data),
    )
    for arm, item in result.items():
        print(arm, item["counts"], item["effect"]["all"]["score_20"])


if __name__ == "__main__":
    main()
