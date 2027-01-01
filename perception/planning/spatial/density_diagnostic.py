"""Retrospective follow-up to study sections 10 and 11, isolated from training.

All candidate sets have 16 bins. Their maxima after simulating every candidate
are *oracle coverage* at that depth. The all-survivor NEXT sweep is purposely
not a search policy, nor equivalent to a four-root beam. No action from this
module is played by the benchmark arms.
"""

import argparse
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import cluster_mean
from planning.state import seed_for

from .audit_intervals import corrected
from .futures import HOLD, new_world, restore, step
from .interval_proposals import complete, coverage, intervals, public_inputs, surface
from .next_bench import read
from .next_search import CHILDREN, WIDTH, proposals
from .supports import offsets

GRAPE = 2
GRID = np.arange(512)
CHECKS = (377, 430)
TAGS = ("original", "reserve", "bracket", "eleven", "uniform")


def denser(count, plain, current, tail):
    """Hold the first-drop budget fixed while varying the count of uniform anchors."""
    if not WIDTH // 2 <= count <= WIDTH:
        raise ValueError("anchor count")
    selected = np.linspace(0, len(GRID) - 1, count).round().astype(int).tolist()
    ids, kinds = plain
    missing = []
    for i, j in intervals(GRID, ids):
        if not any(i <= a < j for a in selected):
            priority = 0 if kinds[i] == current else 1 if kinds[i] == current + 1 else 2
            missing.append((priority, j - i, (i + j - 1) // 2))
    selected.extend(a for _, _, a in sorted(missing)[: min(4, WIDTH - count)])
    for a in tail:
        if len(selected) == WIDTH:
            break
        if a not in selected:
            selected.append(a)
    while len(selected) < WIDTH:
        selected.append(
            int(np.abs(GRID[:, None] - GRID[selected]).min(axis=1).argmax())
        )
    return selected


def bracket(xs, current, radii, objects, original, spent, center):
    """Approximate the public grape center range. Never use an object's orientation."""
    pieces = {q[2] for q in objects}
    if GRAPE not in pieces | {current} or not {current, current + 1} & pieces:
        return original
    dx, dy = center
    base_x = xs + ((dx - dy) / math.sqrt(2) if current == GRAPE else 0.0)
    sweeps = []
    for multiplier in (0, -1, 1):
        # Vary only the radius of resting grapes, including when the drop is a grape.
        delta = multiplier * math.hypot(dx, dy)
        expanded = [*radii, radii[GRAPE] + delta]
        disks = [(x, y, len(radii) if k == GRAPE else k) for x, y, k in objects]
        ids, kinds = surface(base_x, current, expanded, disks)
        sweeps.append((ids, np.where(kinds == len(radii), GRAPE, kinds)))
    guards = []
    for target in (current, current + 1):
        for ids, kinds in sweeps:
            if target != current and (kinds == current).any():
                continue
            if (kinds[original + guards] == target).any():
                continue
            spans = [(a, b) for a, b in intervals(GRID, ids) if kinds[a] == target]
            if spans:
                a, b = max(spans, key=lambda w: w[1] - w[0])
                guards.append((a + b - 1) // 2)
            if len(guards) == 2:
                break
        if len(guards) == 2:
            break
    return list(dict.fromkeys(original[: 8 + spent] + guards + original))[:WIDTH]


def choices(xs, current, radii, objects, center):
    if len(xs) != len(GRID) or WIDTH != 16:
        raise ValueError("diagnostic requires full Classic 512")
    plain = surface(xs, current, radii, objects)
    old, _ = complete(GRID, xs, objects, current, radii, plain, 0)
    main, spent = complete(GRID, xs, objects, current, radii, plain, 4)
    tail = main[8 + spent :]
    sets = dict(
        original=old,
        reserve=main,
        bracket=bracket(xs, current, radii, objects, main, spent, center),
        eleven=denser(11, plain, current, tail),
        uniform=denser(16, plain, current, tail),
    )
    if (
        main != denser(8, plain, current, tail)
        or any(
            len(set(v)) != WIDTH or len(v) != WIDTH or set(v) - set(GRID)
            for v in sets.values()
        )
        or sets["bracket"][: 8 + spent] != main[: 8 + spent]
    ):
        raise ValueError("changed anchor or action budget")
    return sets


def evaluate_actions(world, p, branch, ob, index, sets):
    root = world.snapshot("exact")
    expected = int(ob["global"][p.S : 2 * p.S].argmax())
    changed = set(sets["bracket"]) != set(sets["reserve"])
    follow = set(sets["bracket"] + sets["reserve"]) if changed else set()
    bins = range(512) if index in CHECKS else sorted(set().union(*sets.values()))
    one = {}
    second = {}
    for a in bins:
        branch.restore(root)
        branch.reseed_future(seed_for("offset-dev-compare-next", index))
        obs, g, dead, cut, _ = step(branch, a)
        if cut:
            raise ValueError("unexpected first-drop censoring")
        one[a] = None if dead else g
        if dead or a not in follow:
            continue
        if int(obs["global"][: p.S].argmax()) != expected:
            raise ValueError("revealed token differs from public NEXT")
        options = proposals(
            branch, obs, p, CHILDREN, seed_for("public-candidates", index, a)
        )
        if len(set(options)) != CHILDREN:
            raise ValueError("not 12 legal alternatives")
        node = branch.snapshot("exact")
        post = {}
        for b in options:
            branch.restore(node)
            _, gain, terminal, cut, _ = step(branch, b)
            if cut:
                raise ValueError("unexpected second-drop censoring")
            post[b] = None if terminal else g + gain
        second[a] = post

    def stats(selected):
        viable = [one[a] for a in selected if one[a] is not None]
        return dict(
            live=len(viable),
            max_gain=max(viable, default=None),
            positive=sum(v > 0 for v in viable),
        )

    def best(tag):
        return max(
            (v for a in sets[tag] for v in second.get(a, {}).values() if v is not None),
            default=None,
        )

    return dict(
        one={tag: stats(actions) for tag, actions in sets.items()},
        calls=len(one),
        changes=len(set(sets["bracket"]) - set(sets["reserve"])),
        changed_union=len(follow),
        next_sweeps=len(second),
        two={tag: best(tag) for tag in ("reserve", "bracket")} if changed else None,
        gains=[one[a] for a in bins] if index in CHECKS else None,
        changed_first={str(a): one[a] for a in sorted(follow)},
        continuations={
            str(a): {str(b): v for b, v in q.items()} for a, q in second.items()
        },
    )


def experiment(row, branch, reference):
    if (
        row["split"] == "test"
        or row["index"] != reference["index"]
        or row["episode_seed"] != reference["episode"]
    ):
        raise ValueError("outside development split")
    world, p, ob = restore(row)
    before = world.state_hash()
    legal, xs, k, objects = public_inputs(world, ob, p)
    if not np.array_equal(legal, GRID) or HOLD != 16:
        raise ValueError("changed action contract")
    sets = choices(xs, k, p.radii, objects, offsets(CLASSIC)[GRAPE])
    if set(reference["new"]) != set(sets["reserve"]) or set(
        reference["initial"]
    ) != set(sets["original"]):
        raise ValueError("reference selection drift")
    # The offline center label is inaccessible when constructing candidate sets.
    labels = corrected(
        np.array([world.action_position(int(a)) for a in legal]),
        k,
        p,
        world.frame_state()["objects"],
        CLASSIC,
    )
    stats = {tag: coverage(legal, *labels, k, v) for tag, v in sets.items()}
    if stats["reserve"] != reference["coverage"]["offsets_reserve"]:
        raise ValueError("reference coverage drift")
    result = evaluate_actions(world, p, branch, ob, row["index"], sets)
    if before != world.state_hash():
        raise ValueError("root mutated")
    return dict(
        index=row["index"],
        episode=row["episode_seed"],
        current=k,
        coverage=stats,
        choices=sets if result["changes"] or row["index"] in CHECKS else None,
        static_same=legal[labels[1] == k].tolist() if row["index"] in CHECKS else None,
        **result,
    )


def report(rows):
    if not rows or len({q["index"] for q in rows}) != len(rows):
        raise ValueError("empty or duplicate sample")
    summary = {}
    for tag in TAGS:
        agg = Counter()
        metrics = defaultdict(list)
        for r in rows:
            agg.update(r["coverage"][tag])
            a, b = r["one"]["reserve"], r["one"][tag]
            for key, left, right in (
                ("available", a["live"] > 0, b["live"] > 0),
                ("survivors", a["live"], b["live"]),
                ("positive", a["positive"] > 0, b["positive"] > 0),
                ("max_gain", a["max_gain"], b["max_gain"]),
            ):
                if left is not None and right is not None:
                    metrics[key].append((r["episode"], right - left))
        diff = {}
        for key, values in metrics.items():
            seeds, delta = zip(*values, strict=True)
            diff[key] = cluster_mean(seeds, delta) | dict(
                better=sum(x > 0 for x in delta), worse=sum(x < 0 for x in delta)
            )
        summary[tag] = dict(coverage=dict(agg), difference_from_reserve=diff)
    return dict(
        n=len(rows),
        episodes=len({r["episode"] for r in rows}),
        summary=summary,
        changes=sum(r["changes"] for r in rows),
        changed_roots=sum(bool(r["changes"]) for r in rows),
        first_calls=sum(r["calls"] for r in rows),
        changed_union=sum(r["changed_union"] for r in rows),
        next_calls=sum(r["next_sweeps"] * CHILDREN for r in rows),
        changed_next={str(r["index"]): r["two"] for r in rows if r["two"] is not None},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--selected", action="store_true")
    args = ap.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    root = args.folder
    src = root / "snapshots.json"
    bank = read(src)
    frozen = root / "intervals-512-1000.json"
    refs = read(frozen)["rows"]
    if [q["index"] for q in refs] != [
        i for i, r in enumerate(bank) if r["split"] != "test"
    ]:
        raise ValueError("bank split drift")
    branch, p = new_world()
    signature = digest_obj(
        [digest(src), digest(frozen), digest(Path(__file__)), p.config_hash]
    )
    cache = root / "density-dev" / signature
    cache.mkdir(exist_ok=True, parents=True)
    results = []
    for ref in refs:
        i = ref["index"]
        if args.selected and i not in CHECKS:
            continue
        path = cache / f"{i:04d}.json"
        if not path.exists():
            write_json(path, experiment(bank[i], branch, ref))
        result = read(path)
        if result["index"] != i or result["episode"] != ref["episode"]:
            raise ValueError("wrong cached row")
        results.append(result)
        if len(results) % 50 == 0:
            print("density", len(results), flush=True)
    info = report(results)
    tag = "selected" if args.selected else "dev"
    write_json(
        root / f"density-{tag}.json",
        dict(signature=signature, summary=info, rows=results),
    )
    print(info["n"], info["changes"], info["changed_next"], flush=True)


if __name__ == "__main__":
    main()
