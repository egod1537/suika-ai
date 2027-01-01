"""Inspect the nine post hoc changed roots. Never use these labels for policy updates."""

import argparse
from collections import Counter
from pathlib import Path

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.state import seed_for

from .density_diagnostic import GRAPE, choices
from .futures import new_world, restore, step
from .interval_proposals import public_inputs
from .next_bench import read
from .reply_proposals import reply_sets, segments, status, variants
from .supports import offsets

SELECTED = (101, 141, 244, 356, 377, 430, 525, 738, 992)
EXHAUSTIVE = ((430, 0), (430, 60), (430, 219))


def one(board, expected=None):
    i = board["index"]
    if i not in SELECTED or board["split"] == "test":
        raise ValueError("unregistered development example")
    world, p, ob = restore(board)
    before = world.state_hash()
    preview = int(ob["global"][p.S : 2 * p.S].argmax())
    legal, xs, k, objects = public_inputs(world, ob, p)
    sets = choices(xs, k, p.radii, objects, offsets(CLASSIC)[GRAPE])
    candidates = set(sets["reserve"] + sets["bracket"])
    if set(sets["reserve"]) == set(sets["bracket"]):
        raise ValueError("diagnostic root no longer differs")
    node = world.snapshot("exact")
    branch, _ = new_world()
    summaries = {}
    first = {}
    for a in sorted(candidates):
        branch.restore(node)
        branch.reseed_future(seed_for("offset-dev-compare-next", i))
        child, g, term, cut, _ = step(branch, a)
        if cut:
            raise ValueError("first drop censored")
        first[a] = None if term else g
        if term:
            continue
        if (
            int(child["global"][: p.S].argmax()) != preview
            or not child["action_mask"].all()
        ):
            raise ValueError("wrong public NEXT")
        options = reply_sets(world, child, p, seed_for("public-candidates", i, a))
        if expected is not None:
            canonical = variants(*public_inputs(world, child, p), p.radii)
            if canonical != expected.get((i, a)):
                raise ValueError("frozen choices changed")
        branch_state = branch.snapshot("exact")
        full = (i, a) in EXHAUSTIVE
        pool = range(p.actions) if full else sorted(set().union(*options.values()))
        gains = {}
        for b in pool:
            branch.restore(branch_state)
            _, add, end, trunc, _ = step(branch, b)
            gains[b] = dict(raw=g + add, terminal=end, cut=trunc)
        evaluated = {
            m: status({b: gains[b] for b in v}, legal) for m, v in options.items()
        }
        row = dict(first=g, choices=options, methods=evaluated, unique=len(gains))
        if full:
            row.update(full=status(gains, legal), spans=segments(gains))
        summaries[a] = row
    if world.state_hash() != before:
        raise ValueError("mutated development root")
    arms = {}
    for tag in ("reserve", "bracket"):
        data = [summaries[a] for a in sets[tag] if a in summaries]
        arms[tag] = dict(
            first=sets[tag],
            live=len(data),
            best_first=max((q["first"] for q in data), default=None),
            best_two={
                m: max(
                    (
                        q["methods"][m]["best"]
                        for q in data
                        if q["methods"][m]["best"] is not None
                    ),
                    default=None,
                )
                for m in ("orig", "even", "interval", "gaps")
            },
        )
    return dict(
        index=i,
        seed=board["episode_seed"],
        hash=before,
        preview=preview,
        arms=arms,
        children={str(k): v for k, v in summaries.items()},
        first_count=len(first),
    )


def review(rows):
    children = [q for r in rows for q in r["children"].values()]
    stats = {}
    for method in ("orig", "even", "interval", "gaps"):
        c = Counter()
        for q in children:
            a, b = q["methods"]["orig"], q["methods"][method]
            if a["tried"] != 12 or b["tried"] != 12:
                raise ValueError("NEXT budget mismatch")
            c.update(
                no_live=int(not b["live"]),
                found=int(not a["live"] and bool(b["live"])),
                lost=int(not b["live"] and bool(a["live"])),
                alive=b["live"],
            )
            if a["live"] and b["live"]:
                c.update(
                    higher=int(b["best"] > a["best"]),
                    lower=int(b["best"] < a["best"]),
                    both=1,
                    delta=b["best"] - a["best"],
                )
        stats[method] = dict(c)
    return dict(
        roots=len(rows),
        first_calls=sum(q["first_count"] for q in rows),
        children=len(children),
        calls_per_arm=12 * len(children),
        exhaustive=sum("full" in q for q in children),
        methods=stats,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--reference", type=Path)
    args = ap.parse_args()
    folder = args.folder
    src = folder / "snapshots.json"
    roots = read(src)
    if digest(src) != read(folder / "source-manifest.json")["snapshots"]:
        raise ValueError("changed development set")
    expected = None
    if args.reference:
        original = read(args.reference)
        expected = {(q["index"], q["a"]): q["choices"] for q in original}
        if len(expected) != len(original):
            raise ValueError("repeated reference")
    results = []
    for i in (430, *[j for j in SELECTED if j != 430]):
        if roots[i]["index"] != i:
            raise ValueError("changed source ordering")
        row = one(roots[i], expected)
        results.append(row)
        print(i, len(row["children"]), row["arms"]["reserve"]["best_two"], flush=True)
    if expected is not None and set(expected) != {
        (r["index"], int(a)) for r in results for a in r["children"]
    }:
        raise ValueError("incomplete comparison")
    report = review(results)
    write_json(
        folder / "reply-cases.json",
        dict(
            source=digest(src),
            reference=digest(args.reference) if args.reference else None,
            summary=report,
            rows=results,
        ),
    )
    print(report, flush=True)


if __name__ == "__main__":
    main()
