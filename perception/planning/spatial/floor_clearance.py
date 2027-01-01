"""Static upper-tier floor clearance, kept separate from rewards and forecasts.

A disk below a visible large fruit may clear both hypothetical circles.
Conversely, a disk outside both vertical shadows can intrude on a proposed
layout. Negative observed height excess is possible during overlap recovery.
"""

import argparse
import base64
import csv
from math import hypot, isclose, sqrt
from pathlib import Path

from perception.data.schemas import digest, write_json

from .selected import FIXTURE, PROFILE, case, desktop
from .stage_replay import csv_rows, key, read
from .stages import wall_separation
from .supports import covered, disks


def span(seq):
    """Lowest feasible x for each successive bottom-tangent circle in a given order."""
    if not seq or min(seq) <= 0:
        raise ValueError("radii must be positive")
    centers = []
    for r in seq:
        x = max([r] + [a + 2 * sqrt(r * s) for a, s in centers])
        centers.append((x, r))
    return max(a + r for a, r in centers)


def target(width, radii, lower, left):
    if lower not in (9, 10):
        raise ValueError("watermelon and melon required")
    a, b = radii[lower], radii[19 - lower]
    dy = wall_separation(width, a, b)
    return (
        (a if left else width - a, a, a),
        (width - b if left else b, max(b, a + dy), b),
    )


def gap(x, y, r, pair):
    return min(hypot(x - a, y - b) - (r + s) for a, b, s in pair)


def floor_fit(width, r, pair):
    """Candidate centers are limits of the allowed interval or contacts with a disk."""
    if not 0 < 2 * r <= width:
        raise ValueError("invalid disk")
    possible = {r, width - r}
    for x, y, b in pair:
        dx = sqrt(max(0, (r + b) ** 2 - (r - y) ** 2))
        possible.update((x - dx, x + dx))
    return any(r <= x <= width - r and gap(x, r, r, pair) >= -1e-10 for x in possible)


def geometry(p):
    orders = ((10, 6, 3), (10, 6, 4), (10, 1, 8), (10, 2, 8), (10, 3, 8))
    result = dict(width=p.width, radii=list(p.radii), rows=[], placements={})
    for order in orders:
        minimum = span([p.radii[k] for k in order])
        result["rows"].append(
            dict(order=list(order), span=minimum, slack=p.width - minimum)
        )
    for lower in (10, 9):
        pair = target(p.width, p.radii, lower, True)
        result["placements"][str(lower)] = dict(
            ideal_top=max(y + b for x, y, b in pair),
            clearance=pair[1][1] - pair[1][2],
            fit=[k for k, r in enumerate(p.radii[:9]) if floor_fit(p.width, r, pair)],
        )
    return result


def measure(balls, p):
    large = {
        k: min((o for o in balls if o["k"] == k), key=lambda o: (o["y"], o["id"]))
        for k in (9, 10)
    }
    lower = min(large, key=lambda k: large[k]["y"])
    left = large[lower]["x"] < large[19 - lower]["x"]
    small = [q for q in balls if q["k"] < 9]
    under = covered(small, large.values())
    pair = target(p.width, p.radii, lower, left)
    theoretical = max(y + r for x, y, r in pair)
    actual = max(q["y"] + q["r"] for q in large.values())
    points = []
    for b in small:
        margin = gap(b["x"], b["y"], b["r"], pair)
        points.append(
            dict(
                **b,
                below=(b["id"], b["k"]) in under,
                gap=margin,
                depth=max(0.0, -margin),
                deep=margin < -0.05,
            )
        )
    subset = [q for q in points if q["below"]]
    return dict(
        lower=lower,
        lower_side="L" if left else "R",
        wx=large[10]["x"],
        wy=large[10]["y"],
        mx=large[9]["x"],
        my=large[9]["y"],
        actual_top=actual,
        ideal_top=theoretical,
        top_excess=actual - theoretical,
        below=len(subset),
        nonintruding=sum(q["gap"] >= 0 for q in subset),
        deeply_inside=sum(q["deep"] for q in subset),
        minimum_gap=min((q["gap"] for q in subset), default=None),
        outside_intruders=sum(not q["below"] and q["gap"] < 0 for q in points),
        below_depth=sum(q["depth"] for q in subset),
        all_depth=sum(q["depth"] for q in points),
        ideal=pair,
        small=points,
    )


def compare(row, measurement):
    for k in ("lower", "below", "nonintruding", "deeply_inside"):
        if int(row[k]) != measurement[k]:
            raise ValueError("different geometric counts")
    if row["lower_side"] != measurement["lower_side"]:
        raise ValueError("different orientation")
    for k in ("wx", "wy", "mx", "my", "top_excess", "minimum_gap"):
        if row[k] == "" and measurement[k] is None:
            continue
        if not isclose(float(row[k]), measurement[k], abs_tol=1e-7):
            raise ValueError(f"different placement at {k}")


def reproduce(folder, archive):
    env, p, selected = case()
    files = [
        archive / n
        for n in ("floor-fit.csv", "scores.csv", "corner.csv", "schedule.csv")
    ]
    records = {}
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        for q in csv.DictReader(f):
            src = q["source"]
            arm = key(q) if src != "example" else "selected"
            idx = src, arm, int(q["seed"]), int(q["turn"])
            if idx in records:
                raise ValueError("duplicate measured scene")
            records[idx] = q
    sources = {path.stem: csv_rows(path) for path in files[1:]}
    previous = {}
    for source, name in (
        ("scores", "study"),
        ("corner", "corner"),
        ("example", "selected"),
    ):
        for row in read(folder / f"stage-{name}-rows.json"):
            if "WM" in row["held"]:
                previous[source, row["arm"], row["seed"]] = row["held"]["WM"]
    expected = {(*k, v) for k, v in previous.items()}
    expected.update(("example", "selected", 225, t) for t in (338, 358, 369))
    if expected != set(records):
        raise ValueError("expected first WM holds or registered example frames")
    results = []
    for (source, arm, seed), turn in sorted(previous.items()):
        if source == "example":
            actions = selected["actions"]
            hold = selected["delay"]
            final = selected["score"]
        else:
            data = sources[source][arm, seed]
            actions = base64.b64decode(data["actions_b64"], validate=True)
            hold = int(data["delay"])
            final = int(data["score"])
        env.reset(seed)
        first = None
        tracking = []
        for t, a in enumerate(actions, 1):
            step = desktop(env, p, a, hold)
            if step["truncated"] or (step["terminal"] and t != len(actions)):
                raise ValueError("unexpected ending")
            objects = env.frame_state()["objects"]
            if (
                first is None
                and not step["terminal"]
                and {9, 10} <= {q["type"] for q in objects}
            ):
                first = t
            marker = (source, arm, seed, t)
            if marker in records or (seed == 1054 and t in (324, 347)):
                placement = measure(list(disks(objects, p, PROFILE)), p)
                if marker in records:
                    compare(records[marker], placement)
                row = dict(
                    source=source,
                    arm=arm,
                    seed=seed,
                    turn=t,
                    matched=marker in records,
                    score=step["score"],
                    **placement,
                )
                tracking.append(row)
                results.append(row)
        if first != turn or env.score != final:
            raise ValueError("different first live pair or score")
        last = {(q["id"], q["type"]) for q in objects}
        for match in tracking:
            for q in match["small"]:
                q["retained"] = (q["id"], q["k"]) in last
    totals = {}
    for scope in ("scores", "corner", "example"):
        rows = [r for r in results if r["matched"] and r["source"] == scope]
        below = [q for r in rows for q in r["small"] if q["below"]]
        groups = {
            "free": [q for q in below if q["gap"] >= 0],
            "near": [q for q in below if -0.05 <= q["gap"] < 0],
            "deep": [q for q in below if q["deep"]],
        }
        totals[scope] = dict(
            frames=len(rows),
            distinct_seeds=len({r["seed"] for r in rows}),
            negative=sum(r["top_excess"] < 0 for r in rows),
            below=len(below),
            outside_intruders=sum(r["outside_intruders"] for r in rows),
            **{
                k: dict(n=len(v), retained=sum(q["retained"] for q in v))
                for k, v in groups.items()
            },
        )
    return dict(
        profile=p.config_hash,
        geometry=geometry(p),
        rows=results,
        summary=totals,
        inputs={path.name: digest(path) for path in files + [FIXTURE]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = parser.parse_args()
    result = reproduce(args.folder, args.archive)
    write_json(args.folder / "floor-clearance.json", result)
    print(result["geometry"])
    print(result["summary"])
