"""Release first-contact coverage with one-drop outcomes and checked NEXT maxima."""

import argparse
from collections import Counter
from pathlib import Path

from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table

from .density_diagnostic import TAGS, WIDTH, report
from .next_bench import read


def verify_overlap(rows, dense):
    """Every changed root and every surviving root action must match the dense archive."""
    reference = {(q["board"], q["first"]): q["methods"]["orig"] for q in dense["rows"]}
    if len(reference) != len(dense["rows"]) or len(reference) != dense["children"]:
        raise ValueError("duplicate child")
    changes = []
    for q in rows:
        if not q["changes"]:
            if q["two"] is not None or q["continuations"]:
                raise ValueError("unexpected NEXT search")
            continue
        left, right = (set(q["choices"][t]) for t in ("reserve", "bracket"))
        viable = {int(a) for a, v in q["changed_first"].items() if v is not None}
        if (
            len(left) != WIDTH
            or len(right) != WIDTH
            or len(right - left) != q["changes"]
            or left | right != {int(a) for a in q["changed_first"]}
            or set(map(int, q["continuations"])) != viable
        ):
            raise ValueError("different candidate list")
        best = {}
        for a in sorted(viable):
            ref = reference.pop((q["index"], a), None)
            reply = q["continuations"][str(a)]
            live = [v for v in reply.values() if v is not None]
            best[a] = max(live, default=None)
            if len(reply) != 12 or ref != dict(live=len(live), best=best[a]):
                raise ValueError("NEXT outcomes disagree")
        for name, bins in (("reserve", left), ("bracket", right)):
            scores = [q["changed_first"][str(a)] for a in viable & bins]
            r = q["one"][name]
            if r != dict(
                live=len(scores),
                max_gain=max(scores, default=None),
                positive=sum(s > 0 for s in scores),
            ):
                raise ValueError("different first move")
            if (
                max(
                    (best[a] for a in viable & bins if best[a] is not None),
                    default=None,
                )
                != q["two"][name]
            ):
                raise ValueError("different second move")
        changes.append(
            dict(
                index=q["index"],
                removed=sorted(left - right),
                added=sorted(right - left),
                first=q["changed_first"],
                two=q["two"],
            )
        )
    if reference:
        raise ValueError("missing first actions")
    return changes


def publish(folder, out):
    source = folder / "density-dev.json"
    records = read(source)
    rows = records["rows"]
    development = [r for r in read(folder / "snapshots.json") if r["split"] != "test"]
    if [(r["index"], r["episode"]) for r in rows] != [
        (r["index"], r["episode_seed"]) for r in development
    ]:
        raise ValueError("changed development split")
    counts = Counter(r["episode"] for r in rows)
    if (
        len(counts) != 210
        or len(rows) != 840
        or len({r["state_hash"] for r in development}) != len(rows)
        or report(rows) != records["summary"]
    ):
        raise ValueError("invalid block sample or summary")
    dense = read(out / "study-next.json")["dense"]
    changed = verify_overlap(rows, dense)
    # Compact anonymous game indices retain the resampling unit without disclosing seeds.
    group = {k: n for n, k in enumerate(sorted(counts))}
    observations = []
    for q in rows:
        row = dict(
            index=q["index"],
            episode=group[q["episode"]],
            current=q["current"],
            changes=q["changes"],
        )
        for name in TAGS:
            c = q["coverage"][name]
            for k in ("available", "higher_when_absent", "intervals"):
                if c[k] != q["coverage"]["reserve"][k]:
                    raise ValueError("changed denominator")
                row[k] = c[k]
            for k in ("miss_same", "miss_higher_when_absent", "missed", "missed_any"):
                row[f"{name}_{k}"] = c[k]
            for k, v in q["one"][name].items():
                row[f"{name}_{k}"] = v
        observations.append(row)
    export(out / "density.csv", table(list(observations[0]), observations))
    export(
        out / "density.json",
        dict(
            source_sha=digest(source),
            signature=records["signature"],
            width=WIDTH,
            use="retrospective development oracle only, one step for every board and two for changed lists",
            hold=16,
            verified_children=dense["children"],
            scenes_per_episode=dict(Counter(counts.values())),
            changed=changed,
            summary=records["summary"],
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    publish(args.folder, args.output)
