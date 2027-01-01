"""Track actual late-game geometry one physics tick at a time.

All inputs are replays. The photo-finish before a contact is often absent
from decision-boundary snapshots. A clear is an engine event only. None of
the geometric predicates is a label for whether a board can be solved.
"""

import argparse
import base64
from collections import Counter
from itertools import combinations
from math import hypot, sqrt
from pathlib import Path

from perception.data.schemas import digest, write_json

from .selected import PROFILE, case, desktop
from .stage_replay import csv_rows, read
from .stages import wall_separation
from .supports import disks


def inward(width, r, dy):
    """Total inward displacement needed from opposite walls at a given vertical offset."""
    if r <= 0 or width < 2 * r:
        raise ValueError("bad disk")
    if abs(dy) > 2 * r:
        return None
    return max(0.0, width - 2 * r - sqrt((2 * r) ** 2 - dy**2))


def bounds(p, danger):
    r, s, t = p.radii[8:11]
    return dict(
        width=p.width,
        pineapple_and_watermelon_slack=p.width - 2 * (r + t),
        vertical_top=2 * (s + t),
        vertical_margin=danger - 2 * (s + t),
        melon_level_gap=p.width - 4 * s,
        melon_inward=inward(p.width, s, 0),
        melon_inward_dy1=inward(p.width, s, 1),
        watermelon_max_dx=p.width - 2 * t,
        watermelon_min_dy=wall_separation(p.width, t, t),
    )


def pair(a, b, others):
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    d = hypot(dx, dy)
    gap = d - a["r"] - b["r"]
    closing = (
        None if d == 0 else ((a["vx"] - b["vx"]) * dx + (a["vy"] - b["vy"]) * dy) / d
    )
    between = []
    if gap > 0:
        for q in others:
            if q["id"] in (a["id"], b["id"]):
                continue
            u, v = q["x"] - a["x"], q["y"] - a["y"]
            along = min(d - b["r"], max(a["r"], (u * dx + v * dy) / d))
            if hypot(u - along * dx / d, v - along * dy / d) < q["r"]:
                between.append(q["id"])
    return dict(gap=gap, closing=closing, dx=dx, dy=dy, between=sorted(between))


def report_scene(frame, p):
    bodies = frame["objects"]
    # The last three kinds have no center offset. Use the exact collider centers
    # for smaller intervening fruit, including a rotating grape.
    balls = [
        q | dict(vx=b["vx"], vy=b["vy"])
        for q, b in zip(disks(bodies, p, PROFILE), bodies, strict=True)
    ]
    grouped = {k: [q for q in balls if q["k"] == k] for k in (8, 9, 10)}
    states = []
    for w in grouped[10]:
        for m in grouped[9]:
            g = pair(w, m, balls)
            high = w["y"] > m["y"]
            same = (w["x"] - p.width / 2) * (m["x"] - p.width / 2) > 0
            aligned = abs(g["dx"]) <= m["r"]
            opposite = [
                q
                for q in grouped[8]
                if (w["x"] - p.width / 2) * (q["x"] - p.width / 2) < 0
            ]
            states.append(
                dict(
                    **g,
                    watermelon_above=high,
                    same_side=same,
                    over_center=high and aligned,
                    opposite_pineapples=len(opposite),
                    reverse_layout=same and high and aligned and len(opposite) >= 2,
                )
            )
    active = {}
    for k in grouped:
        for a, b in combinations(grouped[k], 2):
            key = (k, *sorted([a["id"], b["id"]]))
            active[key] = pair(a, b, balls)
    return states, active, {q["id"] for q in balls}


class History:
    def __init__(self):
        self.tracks = {}
        self.events = {}
        self.flags = Counter()
        self.first = None
        self.marks = []
        self.ticks = 0
        self.last = None

    def capture(self, frame, p, turn, decision=False):
        time = frame["total_ticks"]
        if self.last is not None and time != self.last + 1:
            raise ValueError("nonconsecutive physics samples")
        self.ticks += 1
        self.last = time
        states, active, ids = report_scene(frame, p)
        flags = {
            k: any(q[k] for q in states)
            for k in ("watermelon_above", "same_side", "over_center", "reverse_layout")
        }
        if states:
            self.flags.update(wm=1, **{k: int(v) for k, v in flags.items()})
            if self.first is None:
                self.first = min(states, key=lambda q: q["gap"])
        if decision:
            self.marks.append(
                dict(
                    turn=turn,
                    tick=time,
                    wm=len(states),
                    min_gap=min((q["gap"] for q in states), default=None),
                    max_opposite=max(
                        (q["opposite_pineapples"] for q in states), default=0
                    ),
                    **flags,
                )
            )
        for key, q in active.items():
            k, a, b = key
            point = dict(tick=time, turn=turn, **q)
            if key not in self.tracks:
                self.tracks[key] = dict(
                    k=k,
                    ids=[a, b],
                    start=point,
                    closest=point,
                    last=point,
                    approaching=0,
                    observations=0,
                    blocked=0,
                    lost_blocker=0,
                    cleared_segment=0,
                    blocker_consumed=0,
                )
            t = self.tracks[key]
            if t["observations"] and t["last"]["tick"] + 1 != time:
                raise ValueError("nonconsecutive pair")
            previous = set(t["last"]["between"])
            t["lost_blocker"] += len(previous - set(q["between"]))
            t["blocker_consumed"] += len(previous - ids)
            t["cleared_segment"] += int(bool(previous) and not q["between"])
            t["last"] = point
            t["observations"] += 1
            t["approaching"] += int(q["closing"] is not None and q["closing"] > 0)
            t["blocked"] += int(bool(q["between"]))
            if q["gap"] < t["closest"]["gap"]:
                t["closest"] = point

    def merges(self, events):
        for e in events:
            k = e["input_type"]
            if k >= 8:
                key = (k, *sorted((e["first"], e["second"])))
                if key in self.events:
                    raise ValueError("duplicate pair merge")
                self.events[key] = e["tick"]

    def finish(self):
        for key, t in self.tracks.items():
            t["merge_tick"] = self.events.get(key)
            if t["merge_tick"] is not None and t["last"]["tick"] + 1 != t["merge_tick"]:
                raise ValueError("unobserved final approach")
        return dict(
            ticks=self.ticks,
            first=self.first,
            flags=dict(self.flags),
            marks=self.marks,
            pairs=list(self.tracks.values()),
            events=[
                dict(kind=k, ids=[a, b], tick=t, tracked=(k, a, b) in self.tracks)
                for (k, a, b), t in self.events.items()
            ],
        )


def replay(env, p, actions, wait, label):
    env.reset(label["seed"])
    start = label["held"]["WM"]
    last = next(iter(label["clears"]), label["drops"])
    h = History()
    if len(actions) != label["drops"] or last < start or not 0 <= wait <= 55:
        raise ValueError("different source game")
    for t, a in enumerate(actions, 1):
        if t <= start or t > last:
            desktop(env, p, a, wait)
            if t == start:
                h.capture(env.frame_state(), p, t, True)
                if not h.first or env.is_finished():
                    raise ValueError("missing first live WM pair")
            continue
        env.begin_desktop_decision_at_position(a, env.action_position(a))
        elapsed = None
        while not env.is_finished():
            env.tick()
            if env.can_drop():
                elapsed = 0 if elapsed is None else elapsed + 1
            end = env.is_finished() or elapsed == wait
            h.capture(env.frame_state(), p, t, end and not env.is_finished())
            if end:
                break
        info = env.last_result()[4]
        if info["turn"] != t or info["error"] or env.is_truncated():
            raise ValueError("incomplete physics sweep")
        h.merges(info["merge_events"])
    result = h.finish()
    if (
        env.score != label["score"]
        or not env.is_terminated()
        or sum(e["kind"] == 10 for e in result["events"]) != int(bool(label["clears"]))
    ):
        raise ValueError("different episode")
    return dict(
        seed=label["seed"],
        arm=label["arm"],
        hold=wait,
        from_turn=start,
        through=last,
        score=env.score,
        **result,
    )


def run(folder, archive):
    env, p, example = case()
    rows = []
    files = {}
    for name, filename in (
        ("study", "scores.csv"),
        ("corner", "corner.csv"),
        ("selected", None),
    ):
        path = folder / f"stage-{name}-rows.json"
        files[path.name] = digest(path)
        if filename:
            scores = csv_rows(archive / filename)
            files[filename] = digest(archive / filename)
            if read(folder / f"stage-{name}.json")["source"]["csv"] != files[filename]:
                raise ValueError("different history")
        for q in read(path):
            if "WM" not in q["held"]:
                continue
            if filename:
                src = scores[q["arm"], q["seed"]]
                actions = base64.b64decode(src["actions_b64"], validate=True)
                wait = int(src["delay"])
            else:
                actions, wait = example["actions"], example["delay"]
            row = replay(env, p, actions, wait, q)
            print(
                name, q["seed"], q["arm"], row["flags"], len(row["pairs"]), flush=True
            )
            rows.append(dict(group=name, **row))
    return dict(
        files=files,
        profile=p.config_hash,
        rows=rows,
        bounds=bounds(p, read(PROFILE)["danger_line"]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = ap.parse_args()
    report = run(args.folder, args.archive)
    write_json(args.folder / "large-routes.json", report)
    print(report["bounds"])
