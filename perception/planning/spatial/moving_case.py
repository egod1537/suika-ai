"""Reproduce the selected strawberry rescue and scan the same prefix at 512 x values.

Only the incoming strawberry sweeps the fine coordinates. Every earlier drop
uses its original 64-bin coordinate. This does not represent a 512-bin game.
"""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from perception.data.schemas import digest, write_json

from .futures import new_world
from .moving_centers import LAGS, center, choices, target
from .next_search import proposals
from .selected import PROFILE, desktop
from .stage_replay import csv_rows
from .supports import disks
from .terminal_audit import WAITS
from .terminal_pairs import prefix

SEED = 1123


def observe(root, p, grid):
    ob = root.observe()
    xs = np.linspace(
        grid.action_position(0),
        grid.action_position(grid.schema()["actions"] - 1),
        grid.schema()["actions"],
    )
    moving = target(ob, p)
    sets = {}
    for w in (12, 16):
        pools = choices(ob, p, xs, w)
        if len(xs) == p.actions and set(proposals(root, ob, p, w, 0)) != set(
            pools["base"]
        ):
            raise ValueError("expected the original candidate set")
        sets[str(w)] = pools
    return dict(
        target=moving,
        centers={str(t): center(moving, xs, p.hz, t) for t in (0, *LAGS)}
        if moving
        else {},
        sets=sets,
    )


def trace_top(env, p):
    f = env.frame_state()
    scores = [
        q["y"] + q["r"] - f["danger_line"] for q in disks(f["objects"], p, PROFILE)
    ]
    return max(scores, default=None)


def sweep(root, p, grid, b, delay, *, tracking=False):
    w = root.clone()
    x = grid.action_position(b)
    a = (
        b
        if grid is root
        else round(b * (p.actions - 1) / (grid.schema()["actions"] - 1))
    )
    stamp = root.last_result()[4]["total_physics_ticks"]
    w.begin_desktop_decision_at_position(a, x)
    while not w.is_finished() and not w.can_drop():
        w.tick()
    release = (
        w.last_result()[4]["total_physics_ticks"] - stamp if not w.is_finished() else -1
    )
    row = dict(
        first_wait=delay, bin=b, x=x, first_score=root.score, contact_ticks=release
    )
    previous = 0
    track = []
    for t in WAITS:
        for _ in range(t - previous):
            if w.is_finished():
                break
            if tracking and len(track) < 8:
                track.append(trace_top(w, p))
            w.tick()
        previous = t
        info = w.last_result()[4]
        if (
            info["error"]
            or w.is_truncated()
            or sum(q["points"] for q in info["merge_events"]) != w.score - root.score
        ):
            raise ValueError("invalid second action")
        row[f"live_{t}"] = int(not w.is_finished())
        if t == 28:
            row.update(
                second_score=w.score,
                alive_28=int(not w.is_finished()),
                merge_points=" ".join(str(q["points"]) for q in info["merge_events"]),
                end=info["termination_reason"] or "live",
                landed_ticks=info["total_physics_ticks"] - stamp,
                pairs=[[q["first"], q["second"]] for q in info["merge_events"]],
            )
    if tracking:
        row["top_excess_after_release"] = track
    return row


def check(q, ref, fruit):
    for k in (
        "first_wait",
        "bin",
        "first_score",
        "contact_ticks",
        "second_score",
        "alive_28",
        "merge_points",
        "end",
    ):
        if str(q[k]) != ref[k]:
            raise ValueError("different strawberry response at " + k)
    for k, v in (
        ("x", q["x"]),
        ("target_x", fruit["x"]),
        ("vx", fruit["vx"]),
        ("vy", fruit["vy"]),
    ):
        if not math.isclose(float(ref[k]), v, abs_tol=1e-7):
            raise ValueError("different state at " + k)


def summary(rows, inputs, n):
    if [q["bin"] for q in rows] != list(range(n)):
        raise ValueError("incomplete strawberry grid")
    live = {q["bin"] for q in rows if q["alive_28"]}
    return dict(
        bins=n,
        live=sorted(live),
        counts={str(w): sum(q[f"live_{w}"] for q in rows) for w in WAITS},
        centers=inputs["centers"],
        center_live={k: v in live for k, v in inputs["centers"].items()},
        found={
            w: {s: sorted(set(v) & live) for s, v in pools.items()}
            for w, pools in inputs["sets"].items()
        },
    )


def run(archive, *, fine=True):
    path = archive / "moving-target.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    record = csv_rows(archive / "scores.csv")["3:w1/7/28", SEED]
    root, p, ob, a = prefix(SEED, record)
    if (
        len(rows) != 90
        or a != 63
        or root.score != 3152
        or root.frame_state()["turn"] != 300
    ):
        raise ValueError("different selected case")
    src = {(int(r["first_wait"]), int(r["bin"])): r for r in rows}
    desktop(root, p, a, 0)
    original = root.clone()
    for _ in range(28):
        if not original.is_finished():
            original.tick()
    if not original.is_terminated() or original.score != int(record["score"]):
        raise ValueError("different original loss")
    previous = 0
    partial = []
    grids = {}
    for t in range(12, 21):
        for _ in range(t - previous):
            root.tick()
        previous = t
        if root.is_finished() or not root.can_drop():
            raise ValueError("early NEXT unavailable")
        fruit = max(
            (q for q in root.frame_state()["objects"] if q["type"] == 1),
            key=lambda q: q["y"],
        )
        if fruit["id"] != 581:
            raise ValueError("target changed")
        full = []
        public = observe(root, p, root)
        for b in range(64) if t == 16 else range(36, 46):
            r = sweep(root, p, root, b, t, tracking=t == 16 and 38 <= b <= 42)
            if 36 <= b < 46:
                check(r, src.pop((t, b)), fruit)
                partial.append(r)
            if t == 16:
                full.append(r)
        if full:
            grids["64"] = dict(
                inputs=public, summary=summary(full, public, 64), rows=full
            )
            print(grids["64"]["summary"], flush=True)
            if fine:
                grid, _ = new_world()
                grid.reset(0)
                wide = observe(root, p, grid)
                full = []
                for b in range(512):
                    full.append(sweep(root, p, grid, b, t))
                    if not (b + 1) % 64:
                        print("fine", b + 1, 512, flush=True)
                grids["512"] = dict(
                    inputs=wide, summary=summary(full, wide, 512), rows=full
                )
                print(grids["512"]["summary"], flush=True)
        print("checked", t, len(partial), flush=True)
    if src or len(partial) != 90:
        raise ValueError("missing comparisons")
    counts = Counter(q["first_wait"] for q in partial if q["alive_28"])
    return dict(
        seed=SEED,
        original=original.score,
        matched=len(partial),
        alive_by_delay=[counts[w] for w in range(12, 21)],
        files={v.name: digest(v) for v in [path, archive / "scores.csv", PROFILE]},
        local=partial,
        grids=grids,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--small", action="store_true")
    args = ap.parse_args()
    data = run(args.archive, fine=not args.small)
    write_json(
        args.folder / ("strawberry-64.json" if args.small else "strawberry.json"), data
    )
    print(data["matched"], data["alive_by_delay"])


if __name__ == "__main__":
    main()
