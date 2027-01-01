"""Re-run the selected x/time neighbourhood independently from any supplied outcome labels."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import psutil

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json

from .motion_key import MODES, keys, landing_key
from .selected import FIXTURE, PROFILE, START, root

WAITS = (0, 8, *range(16, 41), 55)


def objects(w):
    return [
        (q["type"], q["x"], q["y"], q["vx"], q["vy"])
        for q in w.frame_state()["objects"]
    ]


def move(w, a, x, wait):
    w.begin_desktop_decision_at_position(a, x)
    while not w.is_finished() and not w.can_drop():
        w.tick()
    for _ in range(wait):
        if w.is_finished():
            break
        w.tick()
    info = w.last_result()[-1]
    if info["error"]:
        raise ValueError("counterfactual error")
    return info


def local(w, offset):
    a = round(20 + offset / 8)
    x = (
        w.action_position(20)
        + offset * (w.action_position(21) - w.action_position(20)) / 8
        if offset % 8
        else w.action_position(a)
    )
    return a, x


def trial(w, p, src, original, a, x, delay):
    info = move(w, a, x, delay)
    danger = w.frame_state()["danger_line"]
    actual = objects(w)
    public = w.observe()
    keys_by_source = {
        "state": {mode: keys(actual, p, danger, mode) for mode in MODES},
        "public": {mode: landing_key(public, p, danger, mode) for mode in MODES},
    }
    # Censored or dead first moves may not be conflated with live search candidates.
    sig = {
        source: {mode: digest_obj([w.is_finished(), k]) for mode, k in groups.items()}
        for source, groups in keys_by_source.items()
    }
    top = [q for q in actual if q[0] == 3 and q[2] > 6]
    scores = []
    clear = []
    for n in range(START, 384):
        if n > START:
            if w.is_finished():
                break
            b = src["actions"][n]
            info = move(w, b, original.action_position(b), 28)
        if n < START + 3:
            scores.append(w.score)
        for m in info["merge_events"]:
            if (
                m["input_type"] == 10
                and m["result_type"] is None
                and m["result_id"] is None
            ):
                clear.append(n + 1)
    return dict(
        action=a,
        x=x,
        delay=delay,
        hashes=sig,
        upper_next=top,
        scores=scores,
        first_clear=clear[0] if clear else None,
        success=372 in clear,
        survived_384=not w.is_finished(),
        through=info["turn"],
        end=info["termination_reason"],
        score=w.score,
    )


def collisions(rows, source, mode):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["delay"], r["hashes"][source][mode])].append(r)
    mixed = []
    for seq in groups.values():
        if len({q["success"] for q in seq}) > 1:
            mixed.append(
                [
                    {k: r[k] for k in ("offset", "delay", "success", "upper_next")}
                    for r in seq
                ]
            )
    return dict(
        keys=len(groups),
        mixed=len(mixed),
        conflicting=sum(map(len, mixed)),
        examples=mixed[:3],
    )


def neighbourhood(rows):
    cells = {(r["offset"], r["delay"]): r for r in rows}
    if len(cells) != len(rows):
        raise ValueError("duplicate position/time cell")
    scores = []
    for (x, t), q in cells.items():
        near = [cells.get((x + i, t + j)) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        if None in near:
            continue
        scores.append(
            dict(
                offset=x,
                x=q["x"],
                delay=t,
                center=q["success"],
                clears=sum(r["success"] for r in near),
                survived=sum(r["survived_384"] for r in near),
                minimum_score=min(r["score"] for r in near),
            )
        )
    return sorted(
        scores,
        key=lambda r: (
            -r["clears"],
            -r["survived"],
            -r["minimum_score"],
            r["delay"],
            r["offset"],
        ),
    )


def wide(factory, p, src, folder):
    from merge_sim import Simulator

    # Change the action vocabulary only. Every other historical x remains continuous.
    cfg = json.loads(PROFILE.read_bytes())
    cfg["action_bins"] = 512
    path = folder / "isolated-512.json"
    write_json(path, cfg)
    world = Simulator(str(path))
    world.reset(src["seed"])
    for b in src["actions"][:START]:
        move(world, b, factory.action_position(b), 28)
    if objects(world) != objects(factory) or world.score != factory.score:
        raise ValueError("different starting board")
    return [
        trial(world.clone(), p, src, factory, a, world.action_position(a), 16)
        for a in range(153, 166)
    ]


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    w, p, src = root()
    snap = w.snapshot("exact")
    base = w.state_hash()
    rows = []
    for t in WAITS:
        path = folder / f"local-{t:02}.json"
        sig = digest_obj(
            [
                base,
                digest(PROFILE),
                digest(FIXTURE),
                digest(Path(__file__)),
                digest(Path(__file__).with_name("motion_key.py")),
                t,
            ]
        )
        if path.exists():
            group = json.loads(path.read_bytes())
            if group["identity"] != sig or [
                r["offset"] for r in group["items"]
            ] != list(range(-8, 9)):
                raise ValueError("stale local sweep")
            items = group["items"]
        else:
            items = []
            branch = w.clone()
            for off in range(-8, 9):
                if off != -8:
                    branch.restore(snap)
                a, x = local(w, off)
                items.append(trial(branch, p, src, w, a, x, t) | dict(offset=off))
            write_json(path, dict(identity=sig, items=items))
        rows.extend(items)
        print("wait", t, sum(r["success"] for r in items), flush=True)
    if w.state_hash() != base:
        raise ValueError("mutated source")
    bins = wide(w, p, src, folder)
    report = dict(
        usage=src["usage"],
        profile=digest(PROFILE),
        fixture=digest(FIXTURE),
        cycles=sum(r["success"] for r in rows),
        alive=sum(r["success"] and r["survived_384"] for r in rows),
        collisions={
            source: {k: collisions(rows, source, k) for k in MODES}
            for source in ("state", "public")
        },
        neighbourhood=neighbourhood(rows),
        local=rows,
        bins=bins,
    )
    write_json(folder / "robustness.json", report)
    print(
        "success",
        report["cycles"],
        "of",
        len(rows),
        "512",
        [q["action"] for q in bins if q["success"]],
    )
    print(report["neighbourhood"][:1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/ai-study"))
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    run(ap.parse_args().folder)
