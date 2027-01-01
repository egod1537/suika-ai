"""Ancestry labels for sealed action replays. No policy or reward imports this.

A move can score without the new fruit participating. A projected first target
may be the second partner instead. The vertical projection is descriptive.
Entity IDs and angles are used only after the action sequence has been frozen.
"""

import argparse
import base64
from collections import Counter, defaultdict
from math import cos, sin, sqrt
from pathlib import Path

import numpy as np

from perception.data.schemas import digest, write_json

from .interval_proposals import surface
from .supports import offsets


def trace(before, after, drop_kind, events):
    """Check the whole entity inventory before assigning points to one lineage."""
    live = {o["id"]: o["type"] for o in before}
    final = {o["id"]: o["type"] for o in after}
    if len(live) != len(before) or len(final) != len(after):
        raise ValueError("duplicate ID in frame")
    outputs = {e["result_id"] for e in events if e["result_id"] is not None}
    parents = {e[k] for e in events for k in ("first", "second")}
    incoming = (set(final) | parents) - set(live) - outputs
    if len(incoming) != 1:
        raise ValueError("expected exactly one new drop")
    dropped = incoming.pop()
    live[dropped] = drop_kind
    seen = set(live)
    partners = []
    earned = 0
    last_tick = -1
    for e in events:
        a, b, k = e["first"], e["second"], e["input_type"]
        if (
            a == b
            or live.get(a) != k
            or live.get(b) != k
            or e["tick"] < last_tick
            or e["points"] != (k + 1) * (k + 2) // 2
        ):
            raise ValueError("inconsistent merge lineage")
        last_tick = e["tick"]
        del live[a], live[b]
        target = e["result_id"]
        if k == 10:
            if target is not None or e["result_type"] is not None:
                raise ValueError("highest pair has no child")
        else:
            if target is None or target in seen or e["result_type"] != k + 1:
                raise ValueError("invalid merge child")
            seen.add(target)
            live[target] = k + 1
        if dropped in (a, b):
            earned += e["points"]
            partners.append(b if a == dropped else a)
            dropped = target
    if live != final:
        raise ValueError("missing or extra fruit after drop")
    return partners, earned


def projection(xs, k, radii, objects, centers):
    """Reconstruct circular collision centers only on the offline labeling side."""
    balls = []
    for q in objects:
        kind = q["type"]
        u, v = centers[kind]
        x, y = q["x"], q["y"]
        if u or v:
            c, s = cos(q["angle"]), sin(q["angle"])
            x += c * u - s * v
            y += s * u + c * v
        balls.append((x, y, kind))
    u, v = centers[k]
    return surface(xs + (u - v) / sqrt(2), k, radii, balls)


def summarize(rows):
    totals = defaultdict(Counter)
    for row in rows:
        for group, values in row["ancestry"].items():
            totals[group].update(values)
    return {k: dict(v) for k, v in sorted(totals.items())}


class DropAudit:
    def __init__(self, env, profile, path):
        self.xs = np.array([env.action_position(i) for i in range(profile.actions)])
        self.radii = profile.radii
        self.centers = offsets(path)
        self.previous = env.frame_state()["objects"]
        self.stats = defaultdict(Counter)

    def record(self, env, k, action, events, gain, ended):
        before = self.previous
        after = env.frame_state()["objects"]
        partners, own = trace(before, after, k, events)
        if sum(m["points"] for m in events) != gain or gain < own:
            raise ValueError("score and merge points differ")
        ids, kinds = projection(self.xs, k, self.radii, before, self.centers)
        first = int(kinds[action])
        predicted = before[ids[action]]["id"] if ids[action] >= 0 else None
        match = bool((kinds == k).any())
        direction = (
            "direct"
            if first == k
            else "toward_higher"
            if first == k + 1
            else "elsewhere"
        )
        names = ["all", direction]
        if match:
            names.append("visible")
            if first != k:
                names.extend(["skipped", "skip_" + direction])
        else:
            names.extend(["absent", "absent_" + direction])
        # Compare a narrow band at the same physical scale on both grids.
        # Integer bin steps avoid asymmetric rounding in action_position().
        near = np.abs(np.arange(len(self.xs)) - action) * 63 <= len(self.xs) - 1
        if first in (k, k + 1):
            other = k if first == k + 1 else k + 1
            if np.any((kinds == other) & near):
                names.extend(["boundary", "boundary_" + direction])
        counts = dict(
            turns=1,
            scored=int(gain > 0),
            merged=int(bool(partners)),
            other_only=int(gain > 0 and not partners),
            multi=int(len(partners) >= 2),
            targeted_first=int(bool(partners) and partners[0] == predicted),
            targeted_second=int(len(partners) >= 2 and partners[1] == predicted),
            points=gain,
            own_points=own,
            ended=int(ended),
            live_multi=int(not ended and len(partners) >= 2),
        )
        for name in names:
            self.stats[name].update(counts)
        self.previous = after

    def finish(self, row):
        totals = self.stats["all"]
        if (
            totals["turns"] != row["drops"]
            or totals["points"] != row["score"]
            or totals["ended"] != int(row["gameover"])
            or totals["scored"] != totals["merged"] + totals["other_only"]
            or totals["turns"]
            != self.stats["visible"]["turns"] + self.stats["absent"]["turns"]
        ):
            raise ValueError("drop audit mismatch")
        return {k: dict(v) for k, v in sorted(self.stats.items()) if v}


def archived(source, folder):
    from .selected import case
    from .stage_replay import csv_rows, replay

    table = csv_rows(source)
    env, p, _ = case()
    arm = "3:w1/7/28"
    rows = []
    for seed in range(1000, 1128):
        q = table[arm, seed]
        game = dict(
            seed=seed,
            actions=list(base64.b64decode(q["actions_b64"], validate=True)),
            score=int(q["score"]),
            drops=int(q["turns"]),
            terminal=True,
        )
        r = replay(env, p, game, hold=28, save=False, trace_drops=True)
        rows.append(r["row"])
    result = summarize(rows)
    write_json(
        folder / "drop-ancestry-64.json",
        dict(
            arm=arm,
            csv=digest(source),
            profile=p.config_hash,
            games=len(rows),
            totals=result,
            by_seed=[dict(seed=q["seed"], ancestry=q["ancestry"]) for q in rows],
        ),
    )
    print(result["all"], result.get("skip_toward_higher"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = ap.parse_args()
    archived(args.csv, args.folder)
