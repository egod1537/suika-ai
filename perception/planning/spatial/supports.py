"""Descriptive geometry of fruit below large disks. IDs are used only for auditing."""

import json
from collections import Counter
from functools import lru_cache
from math import cos, sin
from pathlib import Path

GAP = 0.23
LAG = 32


@lru_cache
def offsets(path):
    return [
        (t.get("center_x", 0), t.get("center_y", 0))
        for t in json.loads(Path(path).read_bytes())["tokens"]
    ]


def disks(objects, p, path):
    corrections = offsets(path)
    for o in objects:
        k = o["type"]
        u, v = corrections[k]
        c, s = cos(o["angle"]), sin(o["angle"])
        yield dict(
            id=o["id"],
            k=k,
            r=p.radii[k],
            x=o["x"] + c * u - s * v,
            y=o["y"] + s * u + c * v,
        )


def covered(balls, large):
    """A vertical center ray intersects the upper disk. It may still roll free."""
    return {
        (p["id"], p["k"])
        for q in large
        for p in balls
        if p["k"] < q["k"] and p["y"] < q["y"] and abs(p["x"] - q["x"]) < q["r"]
    }


def mass(items):
    return sum(1 << k for _, k in items)


def proximity(ball, width):
    floor = max(0.0, ball["y"] - ball["r"])
    wall = max(0.0, min(ball["x"], width - ball["x"]) - ball["r"])
    area = (
        ("corner" if wall <= GAP else "floor")
        if floor <= GAP
        else ("wall" if wall <= GAP else "neither")
    )
    return dict(floor=floor, wall=wall, area=area)


def layout(balls, width):
    """Describe both reflected variants of each route. Do not choose a side."""
    tops = [p for p in balls if p["k"] >= 9]
    union = covered(balls, tops)
    below = {str(q["k"]): [] for q in tops}
    for b in tops:
        under = covered(balls, [b])
        below[str(b["k"])].append(
            dict(n=len(under), mass=mass(under), **proximity(b, width))
        )
    route = None
    if all(any(o["k"] == k for o in balls) for k in (8, 9, 10)):
        candidates = []
        for w in (p for p in balls if p["k"] == 10):
            for m in (p for p in balls if p["k"] == 9):
                for pine in (p for p in balls if p["k"] == 8):
                    dw, dm = abs(w["x"] - pine["x"]), abs(m["x"] - pine["x"])
                    candidates.append(
                        (
                            min(dw, dm),
                            max(dw, dm),
                            "W" if dw < dm else "M" if dm < dw else "tie",
                        )
                    )
        route = min(candidates)[2]
    return dict(
        pieces=len(balls),
        under_n=len(union),
        under_mass=mass(union),
        below=below,
        nearer=route,
    ), union


class Supports:
    def __init__(self, profile, path):
        self.p = profile
        self.path = path
        self.markers = {}
        self.waiting = {}
        self.later_w = []

    def observe(self, env, events, t, live):
        made = {e["result_type"] for e in events}
        if 10 in made:
            self.later_w.append(t)
        new = (made & {8, 9, 10}) - self.markers.keys()
        if not live or (not new and t not in self.waiting):
            return
        balls = list(disks(env.frame_state()["objects"], self.p, self.path))
        now = {(q["id"], q["k"]) for q in balls}
        for level, group in self.waiting.pop(t, []):
            kept = group & now
            self.markers[level].update(kept_n=len(kept), kept_mass=mass(kept))
        for level in sorted(new):
            options = [q for q in balls if q["k"] == level]
            if not options:
                continue
            big = min(options, key=lambda q: (q["y"], q["id"]))
            group = covered(balls, [big])
            self.markers[level] = dict(
                level=level,
                turn=t,
                pieces=len(balls),
                mass=mass(now),
                under_n=len(group),
                under_mass=mass(group),
                kept_n=None,
                kept_mass=None,
                **proximity(big, self.p.width),
            )
            self.waiting.setdefault(t + LAG, []).append((level, group))

    def finish(self, row):
        from .stages import alive_at

        out = []
        for q in self.markers.values():
            alive = alive_at(row, q["turn"] + LAG)
            if (q["kept_n"] is not None) != (alive is True):
                raise ValueError("support horizon mismatch")
            future = any(k > q["turn"] for k in self.later_w)
            out.append(
                dict(
                    q,
                    live_32=alive,
                    remaining=row["drops"] - q["turn"],
                    later_w=True if future else False if row["gameover"] else None,
                )
            )
        return out


def support_summary(records):
    def describe(rows):
        survivors = [r for r in rows if r["live_32"]]
        counts = Counter(
            {
                field: sum(x[field] for x in survivors)
                for field in ("under_n", "under_mass", "kept_n", "kept_mass")
            }
        )
        return dict(
            n=len(rows),
            later_w=sum(r["later_w"] is True for r in rows),
            unknown=sum(r["later_w"] is None for r in rows),
            live_32=len(survivors),
            unknown_32=sum(r["live_32"] is None for r in rows),
            **counts,
        )

    out = {}
    for k in (8, 9, 10):
        part = [q for q in records if q["level"] == k]
        out[str(k)] = dict(
            all=describe(part),
            **{
                a: describe([q for q in part if q["area"] == a])
                for a in ("corner", "floor", "wall", "neither")
            },
        )
    return out
