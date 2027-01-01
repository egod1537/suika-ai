"""VX02. Compare a glancing hit against two nearby controls and a distant drop."""

import csv
import math

import numpy as np

from experiment_runtime.studies import FOLDER
from planning.long_horizon.statistics import paired

from .interval_proposals import intervals, surface

PLAN = FOLDER / "vx02.json"
SIDES = ("inner", "center", "outer", "far")
APPROACH = 0.01


def locate(legal, xs, k, objects, velocity, radii):
    """Restrict selection to the public vertical projections and linear velocities."""
    if (
        len(objects) != len(velocity)
        or len(objects)
        and np.shape(velocity) != (len(objects), 2)
        or not np.array_equal(legal, np.arange(512))
        or np.shape(xs) != (512,)
        or not np.all(np.diff(xs) > 0)
        or not np.allclose(np.diff(xs), xs[1] - xs[0])
        or not np.isfinite(velocity).all()
    ):
        raise ValueError("invalid public board")
    ids, kinds = surface(xs, k, radii, objects)
    options = []
    for l, r in intervals(legal, ids):
        rank = int(kinds[l])
        if rank <= k or r - l < 3:
            continue
        one = int(ids[l])
        x, y, _ = objects[one]
        mid = int(np.argmin(abs(xs - x)))
        offset = min(mid - l, r - 1 - mid, math.floor(radii[rank] / (xs[1] - xs[0])))
        if offset <= 0:
            continue
        for sign, adj in [(-1, l - 1), (1, r)]:
            if adj not in range(512) or kinds[adj] != rank:
                continue
            two = int(ids[adj])
            u, v, _ = objects[two]
            dist = math.hypot(u - x, v - y)
            gap = dist - 2 * radii[rank]
            if not 0 < gap < 2 * radii[k] or sign * (u - x) <= 0:
                continue
            far = int(np.minimum(abs(xs - x), abs(xs - u)).argmax())
            if ids[far] in (one, two):
                continue
            options.append((gap, -offset, l, r - 1, sign, mid, far, one, two))
    if not options:
        return None
    gap, negative, l, r, sign, mid, far, one, two = min(options)
    x, y, rank = objects[one]
    u, v, _ = objects[two]
    offset = -negative
    dvx, dvy = np.asarray(velocity[one]) - velocity[two]
    closing = float(((u - x) * dvx + (v - y) * dvy) / math.hypot(u - x, v - y))
    actions = dict(
        inner=mid + sign * offset, center=mid, outer=mid - sign * offset, far=far
    )
    return dict(
        first=objects[one],
        other=objects[two],
        k=k,
        level=rank,
        gap=gap,
        left=l,
        right=r,
        mid=mid,
        offset=offset,
        toward_sign=sign,
        closing=closing,
        relative_x={k: float((xs[a] - x) / radii[rank]) for k, a in actions.items()},
        actions=actions,
    )


def verify(r, radii, width):
    q = r["trials"]
    if (
        set(q) != set(SIDES)
        or len({v["action"] for v in q.values()}) != 4
        or r["turn"] < 100
        or not 0 <= r["k"] < r["level"] < len(radii)
        or not 0 < r["gap"] < 2 * radii[r["k"]]
        or r["offset"] < 1
        or r["toward_sign"] not in (-1, 1)
        or not 0 <= r["left"] <= r["right"] < width
        or "closing" in r
        and not math.isfinite(r["closing"])
    ):
        raise ValueError("invalid target, geometry or control")
    for side in SIDES:
        t = q[side]
        a = t["action"]
        inside = r["left"] <= a <= r["right"]
        if (
            a not in range(width)
            or inside != (side != "far")
            or inside
            and a != r["mid"] + r["toward_sign"] * r["offset"] * (1 - SIDES.index(side))
        ):
            raise ValueError("not a symmetric impact or far control")
        if (
            t["pair"] not in (0, 1)
            or t["dead"] not in (0, 1)
            or t["competing"] not in (0, 1)
            or t["score"] < 0
            or t["pair"]
            and (t["competing"] or t["remaining"] != 0)
            or bool(t["competing"]) != (t["remaining"] is None)
            or t["remaining"] is not None
            and not 0 <= t["remaining"] < math.inf
        ):
            raise ValueError("inconsistent pair result")
        if "ticks" in t and (
            type(t["ticks"]) is not int
            or t["ticks"] <= 0
            or bool(t["pair"]) != (t["pair_tick"] is not None)
            or t["pair"]
            and (
                type(t["pair_tick"]) is not int or not 0 < t["pair_tick"] <= t["ticks"]
            )
        ):
            raise ValueError("event outside drop interval")


def read_handoff(path, radii):
    rows = {}
    with path.open(encoding="utf8", newline="") as f:
        for item in csv.DictReader(f):
            seed = int(item["seed"])
            side = item["side"]
            keys = (
                "turn",
                "k",
                "preview",
                "level",
                "left",
                "right",
                "mid",
                "offset",
                "toward_sign",
            )
            base = {k: int(item[k]) for k in keys}
            base.update(panel=item["panel"], gap=float(item["gap"]))
            r = rows.setdefault(seed, dict(**base, trials={}))
            if any(r[k] != v for k, v in base.items()) or side in r["trials"]:
                raise ValueError("different starting states or duplicate side")
            v = {
                k: int(item[k])
                for k in ("action", "pair", "competing", "score", "dead")
            }
            v["remaining"] = float(item["remaining"]) if item["remaining"] else None
            r["trials"][side] = v
    for r in rows.values():
        verify(r, radii, 64)
    return rows


def effects(rows):
    result = {}
    for base in ("center", "far", "inner"):
        group = {}
        for metric in ("pair", "score", "dead"):
            a, b = (
                [r["trials"][side][metric] for r in rows] for side in (base, "outer")
            )
            delta = np.array(b) - a
            stat = paired(a, b)
            group[metric] = dict(
                delta=stat["delta"],
                ci=stat["ci"],
                positive=int((delta > 0).sum()),
                negative=int((delta < 0).sum()),
            )
        result[base] = group
    return result


def summary(rows, timing=False):
    totals = {
        s: {
            k: sum(r["trials"][s][k] for r in rows)
            for k in ("pair", "score", "dead", "competing")
        }
        for s in SIDES
    }
    result = dict(n=len(rows), total=totals, outer_minus=effects(rows))
    if timing:
        for base in ("far", "center"):
            joint = equal = acquired = lost = 0
            for r in rows:
                left, right = (r["trials"][s] for s in (base, "outer"))
                common = min(left["ticks"], right["ticks"])
                a, b = (t["pair_tick"] or math.inf for t in (left, right))
                joint += int(max(a, b) <= common)
                equal += int(a == b and a <= common)
                acquired += int(b <= common < a)
                lost += int(a <= common < b)
            result[base + "_common"] = dict(
                both=joint, same_tick=equal, outer_only=acquired, control_only=lost
            )
    return result
