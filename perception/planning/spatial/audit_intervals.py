"""Coverage only. Offline rotation-aware geometry never enters the policy."""

import argparse
import base64
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception.data.schemas import digest, write_json
from planning.state import seed_for

from .futures import restore
from .interval_proposals import (
    complete,
    coverage,
    public_inputs,
    reserve_proposals,
    surface,
)
from .motion import act
from .next_bench import read
from .next_search import WIDTH, proposals
from .selected import PROFILE, case
from .stage_replay import csv_rows
from .supports import disks, offsets


def corrected(xs, k, p, objects, path):
    dx, dy = offsets(path)[k]
    # Incoming collision center at the nominal initial angle pi/4.
    shifted = xs + (dx - dy) / math.sqrt(2)
    circles = [(o["x"], o["y"], o["k"]) for o in disks(objects, p, path)]
    return surface(shifted, k, p.radii, circles)


def archive(folder, path):
    e, p, _ = case()
    trials = csv_rows(path)
    arm = "3:w1/7/28"
    groups = defaultdict(Counter)
    visits = Counter()
    xs = np.array([e.action_position(i) for i in range(p.actions)])
    legal = np.arange(p.actions)
    for seed in range(1000, 1128):
        r = trials[arm, seed]
        e.reset(seed)
        for action in base64.b64decode(r["actions_b64"], validate=True):
            s = e.frame_state()
            k = s["current_token"]
            scene = s["objects"]
            pieces = [(q["x"], q["y"], q["type"]) for q in scene]
            idx, kinds = corrected(xs, k, p, scene, PROFILE)
            has_same = (kinds == k).any()
            target = k if has_same else k + 1
            name = "same" if has_same else "next_kind"
            visits[name] += 1
            visits[name + "_chosen"] += int(kinds[action] == target)
            visits[name + "_uniform_bins"] += int((kinds == target).sum())
            for reserve in (0, 4):
                picks, spent = complete(
                    legal, xs, pieces, k, p.radii, (idx, kinds), reserve
                )
                groups[str(reserve)].update(coverage(legal, idx, kinds, k, picks))
                groups[str(reserve)].update(
                    reserved=spent, original=int(action in picks)
                )
            _, _, ended, cut, info = act(e, drop_bin=action, hold_ticks=28)
        if (
            not ended
            or cut
            or e.score != int(r["score"])
            or info["turn"] != int(r["turns"])
        ):
            raise ValueError("unreproducible 64-bin sample")
        if (seed + 1) % 16 == 0:
            print("64 bins", seed - 999, flush=True)
    result = dict(
        arm=arm,
        csv=digest(path),
        profile=p.config_hash,
        sample="64-bin retrospective geometry with offsets",
        groups=groups,
        visits=visits,
    )
    write_json(folder / "intervals-64.json", result)
    print(result, flush=True)


def audit(world, p, ob, seed):
    from experiment_runtime.studies import CLASSIC

    t0 = time.perf_counter()
    initial = proposals(world, ob, p, WIDTH, seed)
    t1 = time.perf_counter()
    new = reserve_proposals(world, ob, p, seed)
    t2 = time.perf_counter()
    legal, xs, k, objects = public_inputs(world, ob, p)
    plain = surface(xs, k, p.radii, objects)
    # Actual orientations are used only to score both already-frozen sets.
    corrected_rays = corrected(
        np.array([world.action_position(int(i)) for i in legal]),
        k,
        p,
        world.frame_state()["objects"],
        CLASSIC,
    )
    original, _ = complete(legal, xs, objects, k, p.radii, plain, 0)
    adjusted, spent = complete(legal, xs, objects, k, p.radii, plain, 4)
    if sorted(initial) != sorted(original) or sorted(new) != sorted(adjusted):
        raise ValueError("proposal mismatch")
    comparisons = {}
    for tag, rays in (("public", plain), ("offsets", corrected_rays)):
        for name, actions in (("base", initial), ("reserve", new)):
            comparisons[tag + "_" + name] = coverage(legal, *rays, k, actions)
    return dict(
        initial=initial,
        new=new,
        old_ms=1000 * (t1 - t0),
        new_ms=1000 * (t2 - t1),
        reserved=spent,
        changes=len(set(new) - set(initial)),
        coverage=comparisons,
    )


def bank(folder, n):
    rows = read(folder / "snapshots.json")
    if n > len(rows) or n <= 0:
        raise ValueError("invalid snapshot count")
    results = []
    sums = defaultdict(Counter)
    for i, row in enumerate(rows[:n]):
        if row["split"] == "test":
            continue
        if row["index"] != i:
            raise ValueError("unexpected root")
        world, p, ob = restore(row)
        r = audit(world, p, ob, seed_for("spatial-branch", i))
        results.append(
            dict(index=i, episode=row["episode_seed"], phase=row["phase"], **r)
        )
        for tag, metrics in r["coverage"].items():
            sums[tag].update(metrics)
        if len(results) % 80 == 0:
            print("512 bins", len(results), flush=True)
    result = dict(
        profile=p.config_hash,
        sample="saved development roots only",
        summary=sums,
        seeds=len({q["episode"] for q in results}),
        changed=sum(q["changes"] > 0 for q in results),
        median_ms={
            k: float(np.median([q[k] for q in results])) for k in ("old_ms", "new_ms")
        },
        slots=sum(q["reserved"] for q in results),
    )
    write_json(folder / f"intervals-512-{n}.json", dict(**result, rows=results))
    print(result, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    a = ap.parse_args()
    if a.csv:
        archive(a.folder, a.csv)
    else:
        bank(a.folder, a.count)
