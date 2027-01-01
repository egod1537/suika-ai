"""Budget-neutral moving-target coverage on recorded development decisions.

Static comparison of candidate-list opportunity, not a new policy. Roots
and children are tabulated separately. Child selection always uses the
original recorded NEXT1 beam, including when a root variant would remove its
first action. Outcomes are measured at +16, even for suppressed proposals.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import cluster_mean
from planning.state import seed_for

from .futures import HOLD, new_world, restore, step
from .interval_bench import plan, verify
from .moving_centers import LAGS, choices, target
from .next_bench import read
from .terminal_audit import view
from .terminal_grid import prefix


def result(pools, base, measure):
    if set(pools["base"]) != set(base):
        raise ValueError("baseline proposal drift")
    values = dict(base)
    supplemental = sorted(set().union(*pools.values()) - values.keys())
    for b in supplemental:
        values[b] = measure(b)
    stats = {}
    for name, arms in pools.items():
        scores = [values[a] for a in arms if values[a] is not None]
        stats[name] = dict(
            live=len(scores),
            best=max(scores, default=None),
            positive=sum(x > 0 for x in scores),
        )
        if name != "base":
            new = set(arms) - base.keys()
            removed = set(base) - set(arms)
            if len(new) != len(removed) or len(new) > 1:
                raise ValueError("budget drift")
            stats[name].update(
                added=next(iter(new), None), removed=next(iter(removed), None)
            )
    return dict(stats=stats, extra_calls=len(supplemental))


def candidates(ob, p, grid, first, base, measure):
    if not ob["action_mask"].all() or p.actions != 512 or HOLD != 16:
        raise ValueError("Classic fixed-16 public choices required")
    pools = choices(ob, p, grid, 16 if first else 12)
    return dict(first=first, target=target(ob, p), **result(pools, base, measure))


def measure(board, probes):
    if board["split"] == "test":
        raise ValueError("held-out board")
    w, p, ob = restore(board)
    i = board["index"]
    grid = np.linspace(
        w.action_position(0), w.action_position(p.actions - 1), p.actions
    )
    root = w.snapshot("exact")
    chance = seed_for("spatial-chance", seed_for("spatial-branch", i))
    env, _ = new_world()

    def move(node, a, root_step):
        env.restore(node)
        if root_step:
            env.reseed_future(chance)
        after, g, terminal, cut, _ = step(env, a)
        if cut:
            raise ValueError("censored reply")
        after["global"][p.S : 2 * p.S] = 0
        return after, None if terminal else g

    def gains(rows, key):
        return {q["action"]: None if q["terminal"] else q[key] for q in rows}

    old = gains(probes, "first_raw")
    a = candidates(ob, p, grid, True, old, lambda b: move(root, b, True)[1])
    children = []
    for q in probes:
        if not q["replies"]:
            continue
        key = q["action"]
        after, g = move(root, key, True)
        if (
            g is None
            or g != old[key]
            or int(after["global"][: p.S].argmax()) != board["next"]
        ):
            raise ValueError("different public prefix")
        node = env.snapshot("exact")
        child = candidates(
            after,
            p,
            grid,
            False,
            gains(q["replies"], "raw"),
            lambda b: move(node, b, False)[1],
        )
        children.append(dict(parent=key, **child))
    if w.state_hash() != board["state_hash"]:
        raise ValueError("changed source state")
    return dict(index=i, episode=board["episode_seed"], root=a, children=children)


def last(folder, i):
    path = folder / "terminal-512" / f"{i:03}.json"
    rec = read(path)
    if rec.pop("sha") != digest_obj(rec):
        raise ValueError("changed terminal file")
    game = read(folder / "motion-v2" / f"{i:03}.json")["games"][0]
    w, p, ob = prefix(game)
    check = view(rec["rows"], 512, 16)
    if (
        rec["root"] != w.state_hash()
        or check["seed"] != game["seed"]
        or check["turn"] != game["drops"]
    ):
        raise ValueError("wrong PPO prefix")
    grid = np.linspace(w.action_position(0), w.action_position(511), 512)
    outcomes = {
        q["trial_action"]: (q["points_16"] if q["live_16"] else None)
        for q in rec["rows"]
    }
    old = {
        q["trial_action"]: outcomes[q["trial_action"]]
        for q in rec["rows"]
        if q["plain16"]
    }
    a = candidates(ob, p, grid, True, old, outcomes.__getitem__)
    return dict(index=i, episode=game["seed"], root=a, children=[])


def effects(rows, name):
    tally = Counter()
    delta = []
    for episode, r in rows:
        x, y = (r["stats"][tag] for tag in ("base", name))
        changed = y["added"] is not None
        a, b = x["best"], y["best"]
        tally.update(
            nodes=1,
            moving=int(r["target"] is not None),
            changed=int(changed),
            newly_live=int(a is None and b is not None),
            lost=int(a is not None and b is None),
            neither=int(a is None and b is None),
            live_change=y["live"] - x["live"],
            positive_change=y["positive"] - x["positive"],
        )
        if a is not None and b is not None:
            delta.append((episode, b - a))
            tally.update(improved=int(b > a), worse=int(b < a), both=1)
    groups = [s for s, _ in delta]
    return dict(**tally, effect_both=cluster_mean(groups, [d for _, d in delta]))


def summary(items):
    rows = [(r["episode"], r["root"]) for r in items]
    children = [(r["episode"], q) for r in items for q in r["children"]]
    return dict(
        n=len(items),
        games=len({r["episode"] for r in items}),
        root={str(t): effects(rows, str(t)) for t in LAGS},
        next={str(t): effects(children, str(t)) for t in LAGS} if children else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scope", choices=("dev", "terminal"))
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    args = ap.parse_args()
    folder = args.folder
    if args.scope == "dev":
        sig, signature = plan(folder)
        bank = read(folder / "snapshots.json")
        todo = [
            r
            for r in bank[args.start : args.start + args.count]
            if r["split"] != "test"
        ]
        if (
            args.start < 0
            or args.count <= 0
            or args.start + args.count > len(bank)
            or not todo
        ):
            raise ValueError("invalid range")
        cache = folder / "moving-dev"
        cache.mkdir(exist_ok=True)
        items = []
        for r in todo:
            i = r["index"]
            src = folder / "interval-bank" / f"{i:04}.json"
            tag = digest_obj(
                [
                    digest(src),
                    r["state_hash"],
                    signature,
                    digest(Path(__file__)),
                    digest(Path(__file__).with_name("moving_centers.py")),
                ]
            )
            dst = cache / src.name
            if not dst.exists():
                rec = read(src)
                verify(folder, r, rec, sig, signature)
                item = dict(receipt=tag, **measure(r, rec["stats"]["next1"]["probes"]))
                write_json(dst, dict(**item, sha=digest_obj(item)))
            sample = read(dst)
            if (
                sample.pop("sha") != digest_obj(sample)
                or sample["index"] != i
                or sample["receipt"] != tag
            ):
                raise ValueError("changed input or proposal code")
            items.append(sample)
            if len(items) % 25 == 0:
                print(len(items), len(todo), i, flush=True)
    else:
        if args.start or not 0 < args.count <= 128:
            raise ValueError("expected fixed PPO terminal games")
        items = [last(folder, i) for i in range(args.count)]
    results = summary(items)
    write_json(
        folder / f"moving-{args.scope}-{args.start}-{args.count}.json",
        dict(summary=results, rows=items),
    )
    print(results)


if __name__ == "__main__":
    main()
