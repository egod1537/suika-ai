"""VX01. Keep a direct hit and aim a second shot toward the exposed next tier.

The targeting functions operate on public rows. They never see the preview,
merge IDs, physics angles, counterfactual scores or game RNG.
"""

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.studies import FOLDER
from planning.long_horizon.statistics import paired

from .interval_proposals import complete, intervals, surface

PLAN = FOLDER / "vx01.json"
NAMES = ("away", "center", "toward")


def aim(legal, xs, k, objects, radii):
    if (
        len(legal) != 512
        or not np.array_equal(legal, np.arange(512))
        or np.shape(xs) != (512,)
        or not np.isfinite(xs).all()
        or not np.all(np.diff(xs) > 0)
        or not np.allclose(np.diff(xs), xs[1] - xs[0])
        or not 0 <= k < 5
    ):
        raise ValueError("expected public 512-bin grid")
    ids, kinds = surface(xs, k, radii, objects)
    spans = intervals(legal, ids)
    options = []
    # Labels of the projected contact intervals. Preserve disjoint appearances
    # of the same fruit separately, including either side of an occluder.
    regions = np.full(512, -1)
    for z, (lo, hi) in enumerate(spans):
        regions[lo:hi] = z
        if kinds[lo] != k or hi - lo < 3:
            continue
        hit = int(ids[lo])
        x, y, _ = objects[hit]
        mid = int(np.abs(xs - x).argmin())
        delta = min(mid - lo, hi - 1 - mid, math.floor(radii[k] / (xs[1] - xs[0])))
        if delta <= 0:
            continue
        for side, pos in [(-1, lo - 1), (1, hi)]:
            if pos not in range(512) or kinds[pos] != k + 1:
                continue
            other = int(ids[pos])
            u, v, _ = objects[other]
            if side * (u - x) <= 0:
                continue
            gap = math.hypot(u - x, v - y) - radii[k] - radii[k + 1]
            options.append((gap, lo, side, hi, hit, other, mid, delta))
    if not options:
        return None
    gap, lo, side, hi, hit, other, mid, delta = min(options)
    goals = {n: mid + (i - 1) * side * delta for i, n in enumerate(NAMES)}
    control, _ = complete(legal, xs, objects, k, radii, (ids, kinds), 4)
    alternative = control.copy()
    target = goals["toward"]
    reason = "present" if target in control else "no_duplicate"
    if mid not in control:
        reason = "center_missing"
    elif target not in control:
        groups = Counter(regions[control].tolist())
        redundant = [
            a
            for a in control[8:]
            if a != mid and regions[a] >= 0 and groups[regions[a]] >= 2
        ]
        if redundant:
            # Closest duplicate first, then the least preferred slot.
            victim = min(
                redundant,
                key=lambda a: (
                    min(
                        abs(a - b)
                        for b in control
                        if a != b and regions[a] == regions[b]
                    ),
                    -control.index(a),
                ),
            )
            alternative[control.index(victim)] = target
            reason = "replaced"
    if (
        len(set(alternative)) != 16
        or control[:8] != alternative[:8]
        or set(regions[control]) != set(regions[alternative])
        or reason == "replaced"
        and not {mid, target} <= set(alternative)
    ):
        raise ValueError("changed contact coverage or center")
    return dict(
        positions=goals,
        first=objects[hit],
        other=objects[other],
        offset=delta,
        gap=gap,
        sign=side,
        left=lo,
        right=hi - 1,
        control=control,
        alternative=alternative,
        reason=reason,
        relative={
            name: float((xs[a] - objects[hit][0]) / radii[k])
            for name, a in goals.items()
        },
    )


def check_triplet(row):
    q = row["trials"]
    if (
        set(q) != set(NAMES)
        or row["turn"] < 100
        or row["sign"] not in (-1, 1)
        or row["offset"] < 1
        or not math.isfinite(row["gap"])
    ):
        raise ValueError("invalid triplet")
    for i, name in enumerate(NAMES):
        d = q[name]
        if (
            d["action"] != q["center"]["action"] + (i - 1) * row["sign"] * row["offset"]
            or not row["left"] <= d["action"] <= row["right"]
            or not 0 <= d["second_target"] <= d["first_target"] <= 1
            or d["chain"] < d["first_target"] + d["second_target"]
            or not 0 <= d["chain_score"] <= d["score"]
            or d["dead"] not in (0, 1)
        ):
            raise ValueError("unmatched contact or impossible lineage")


def handoff(path):
    trials = {}
    with Path(path).open(encoding="utf8", newline="") as src:
        for raw in csv.DictReader(src):
            seed = int(raw["seed"])
            arm = raw["side"]
            common = {
                k: int(raw[k])
                for k in ("turn", "k", "preview", "left", "right", "offset")
            }
            common.update(
                sign=int(raw["toward_sign"]),
                panel=raw["panel"],
                gap=float(raw["gap"]),
                center=int(raw["mid"]),
            )
            r = trials.setdefault(seed, dict(**common, trials={}))
            if (
                any(r[k] != v for k, v in common.items())
                or arm in r["trials"]
                or not 0 <= r["left"] <= r["right"] < 64
            ):
                raise ValueError("duplicate side or altered starting board")
            r["trials"][arm] = {
                k: int(raw[k])
                for k in (
                    "action",
                    "first_target",
                    "chain",
                    "second_target",
                    "score",
                    "chain_score",
                    "dead",
                )
            }
    for r in trials.values():
        check_triplet(r)
        if r["trials"]["center"]["action"] != r["center"]:
            raise ValueError("changed center")
    return list(trials.values())


def summary(rows):
    if not rows:
        raise ValueError("missing matched sample")
    for r in rows:
        check_triplet(r)
    totals = {}
    effects = {}
    for name in NAMES:
        xs = [q["trials"][name] for q in rows]
        totals[name] = {
            k: sum(r[k] for r in xs)
            for k in ("first_target", "second_target", "score", "chain_score", "dead")
        }
        totals[name]["multi"] = sum(r["chain"] >= 2 for r in xs)
    for base in ("away", "center"):
        fields = {}
        for field in ("second_target", "score", "dead"):
            a, b = (
                [q["trials"][name][field] for q in rows] for name in (base, "toward")
            )
            dif = np.array(b) - np.array(a)
            est = paired(a, b)
            fields[field] = dict(
                delta=est["delta"],
                ci=est["ci"],
                positive=int((dif > 0).sum()),
                negative=int((dif < 0).sum()),
            )
        effects[base] = fields
    return dict(n=len(rows), total=totals, toward_minus=effects)
