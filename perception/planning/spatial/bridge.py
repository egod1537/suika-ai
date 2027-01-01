"""VX03. Two cherry placements and three probes for the actual public NEXT."""

import csv
import math
from collections import defaultdict

import numpy as np

from experiment_runtime.studies import FOLDER
from planning.long_horizon.statistics import paired

from .interval_proposals import surface

PLAN = FOLDER / "vx03.json"
SIDES = ("toward", "outside")
SHARED = ("panel", "seed", "turn", "preview", "gap", "direction", "mid", "offset")
BASE = ("side", "action", "first_points", "first_dead", "cherry_alive", "ordered")
SECOND = ("reply", "hits", "reaches", "strict", "points", "live")
FIELDS = SHARED + BASE + SECOND
BOOL = ("first_dead", "cherry_alive", "ordered", "hits", "reaches", "strict", "live")


def grid(legal, xs):
    if (
        not np.array_equal(legal, np.arange(512))
        or np.shape(xs) != (512,)
        or not np.isfinite(xs).all()
        or not np.all(np.diff(xs) > 0)
        or not np.allclose(np.diff(xs), xs[1] - xs[0])
    ):
        raise ValueError("invalid public grid")
    return xs[1] - xs[0]


def choose(legal, xs, k, objects, preview, radii):
    step = grid(legal, xs)
    if k != 0 or preview not in range(3):
        return None
    ids, kinds = surface(xs, k, radii, objects)
    delta = 0.8 * (radii[1] + radii[0])
    offset = max(1, int(delta / step + 0.5))
    options = []
    for b in np.flatnonzero(ids[1:] != ids[:-1]) + 1:
        if {kinds[b - 1], kinds[b]} != {1, 2}:
            continue
        d = 1 if kinds[b - 1] == 1 else -1
        s, g = (ids[b - 1], ids[b]) if d == 1 else (ids[b], ids[b - 1])
        x, y, _ = objects[s]
        u, v, _ = objects[g]
        gap = max(0.0, math.hypot(x - u, y - v) - radii[1] - radii[2])
        mid = int(np.abs(xs - x).argmin())
        if (
            0 <= mid - offset
            and mid + offset < len(xs)
            and d * (u - x) >= delta
            and gap <= 2 * radii[0]
        ):
            options.append((gap, int(b), d, mid, tuple(objects[s]), tuple(objects[g])))
    if not options:
        return None
    gap, _, d, mid, berry, grape = min(options)
    return dict(
        gap=gap,
        direction=d,
        mid=mid,
        offset=offset,
        preview=preview,
        berry=berry,
        grape=grape,
    )


def replies(legal, xs, k, objects, anchor, radii, offsets):
    """Find a visible target by location only. Ties are independent of observation order."""
    step = grid(legal, xs)
    if k not in range(3):
        raise ValueError("unsupported NEXT")
    x, y = anchor
    candidates = [(math.hypot(u - x, v - y), u, v) for u, v, c in objects if c == k]
    if candidates:
        _, x, _ = min(candidates)
    u, v = offsets[k]
    center = int(np.abs(xs + (u - v) / math.sqrt(2) - x).argmin())
    spread = max(1, int(radii[k] / step))
    center = min(max(spread, center), len(xs) - 1 - spread)
    return (center - spread, center, center + spread)


def read_rows(path):
    with path.open(encoding="utf8", newline="") as src:
        reader = csv.DictReader(src)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError("different bridge schema")
        return [
            {
                k: v if k in ("panel", "side") else float(v) if k == "gap" else int(v)
                for k, v in row.items()
            }
            for row in reader
        ]


def verify(rows, width):
    groups = defaultdict(lambda: defaultdict(list))
    if not rows or width not in (64, 512):
        raise ValueError("missing comparisons")
    for r in rows:
        if (
            set(r) != set(FIELDS)
            or r["side"] not in SIDES
            or r["turn"] < 40
            or r["preview"] not in range(3)
            or r["direction"] not in (1, -1)
            or not 0 <= r["gap"] <= 0.46
            or not 0 < r["offset"] < width
            or (width == 64 and r["offset"] != 5)
            or not 0 <= r["action"] < width
            or any(r[k] not in (0, 1) for k in BOOL)
            or r["strict"] > min(r["hits"], r["reaches"])
            or r["ordered"] > r["cherry_alive"]
            or not 0 <= r["first_points"] <= r["points"]
        ):
            raise ValueError("invalid geometry or outcome")
        sign = 1 if r["side"] == "toward" else -1
        if r["action"] != r["mid"] + sign * r["direction"] * r["offset"]:
            raise ValueError("asymmetric placements")
        groups[r["seed"]][r["side"]].append(r)
    for pair in groups.values():
        if set(pair) != set(SIDES):
            raise ValueError("missing placement")
        root = pair["toward"][0]
        for trials in pair.values():
            a = trials[0]
            if any(r[k] != root[k] for r in trials for k in SHARED) or any(
                r[k] != a[k] for r in trials for k in BASE
            ):
                raise ValueError("not the same root, NEXT, or first drop")
            if a["first_dead"]:
                if len(trials) != 1 or tuple(a[k] for k in SECOND) != (
                    -1,
                    0,
                    0,
                    0,
                    a["first_points"],
                    0,
                ):
                    raise ValueError("reply after loss")
            else:
                bins = sorted(q["reply"] for q in trials)
                if (
                    len(bins) != 3
                    or len(set(bins)) != 3
                    or 2 * bins[1] != bins[0] + bins[2]
                    or not 0 <= bins[0] < bins[2] < width
                ):
                    raise ValueError("three distinct symmetric replies required")
    return groups


def arm(trials):
    live = [q for q in trials if q["live"]]
    center = sorted(trials, key=lambda q: q["reply"])[len(trials) // 2]
    return dict(
        live=int(bool(live)),
        strict=int(any(q["strict"] for q in live)),
        reach=int(any(q["reaches"] for q in live)),
        best=max((q["points"] for q in live), default=None),
        center_strict=int(center["live"] and center["strict"]),
        center_live=center["live"],
        center_points=center["points"] if center["live"] else None,
    )


def compare(rows):
    totals = {
        s: {
            k: sum(r[s][k] for r in rows)
            for k in ("live", "strict", "reach", "center_strict", "center_live")
        }
        for s in SIDES
    }
    metrics = {}
    for field in (
        "live",
        "strict",
        "best",
        "center_strict",
        "center_live",
        "center_points",
    ):
        vals = np.array(
            [
                [q[s][field] for s in SIDES]
                for q in rows
                if all(q[s][field] is not None for s in SIDES)
            ]
        )
        if vals.size:
            diff = paired(vals[:, 0], vals[:, 1])
            metrics[field] = {
                k: diff[k] for k in ("delta", "ci", "n_games", "wins", "ties")
            }
            metrics[field]["losses"] = len(vals) - diff["wins"] - diff["ties"]
        else:
            metrics[field] = None
    return dict(n=len(rows), total=totals, outside_minus_toward=metrics)


def analyze(rows, width):
    by = defaultdict(list)
    for pair in verify(rows, width).values():
        row = {s: arm(pair[s]) for s in SIDES}
        by["all"].append(row)
        by[str(pair["toward"][0]["preview"])].append(row)
    return dict(
        groups={k: compare(v) for k, v in by.items()},
        second_probes=sum(r["reply"] >= 0 for r in rows),
    )
