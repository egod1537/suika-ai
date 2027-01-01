"""Paired, development-only first-action tests for public contact and motion variants.

No learner consumes these outcomes. Each method independently gets up to 64
logical calls. Identical physical transitions and identical continuation
actions at a given root are shared for cost only, after the choice of a probe.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers
from planning.state import seed_for

from .boundary import refine
from .compare_next import aggregate_rollouts, effect, matches, read_probe
from .futures import STREAMS, legacy, restore, rollout
from .next_bench import RUN, read, setup
from .next_search import BUDGET, WIDTH, select

METHODS = {
    "next1": dict(mode="position", local=False),
    "interval": dict(mode="position", local=False, reserve=4),
    "projected": dict(mode="projected", local=False),
    "selective": dict(mode="selective", local=False),
    "both": dict(mode="projected", local=False, reserve=4),
    "contact": dict(mode="projected", local=True, contact=True),
    "combined": dict(mode="projected", local=True, contact=True, reserve=4),
}
PAIRS = (
    ("next1", "interval"),
    ("next1", "projected"),
    ("next1", "selective"),
    ("projected", "both"),
    ("projected", "contact"),
    ("contact", "combined"),
    ("both", "combined"),
    ("next1", "combined"),
)


def plan(folder):
    sig, _ = setup(folder)
    desc = dict(
        base=sig,
        methods=METHODS,
        streams=STREAMS,
        split="development",
        call_limit=BUDGET,
        outcomes="first action followed by frozen PPO",
        code={
            n: digest(Path(__file__).with_name(n + ".py"))
            for n in ("interval_bench", "interval_proposals", "boundary", "motion_key")
        },
    )
    target = folder / "interval-bank"
    target.mkdir(exist_ok=True)
    path = target / "manifest.json"
    if path.is_file() and read(path) != desc:
        raise ValueError("new interval benchmark needs a separate folder")
    if not path.is_file():
        write_json(path, desc)
    return sig, digest_obj(desc)


def check(name, stats, choice, root):
    opts = METHODS[name]
    probes = stats["probes"]
    n = sum(len(q["replies"]) for q in probes)
    if (
        choice != stats["action"]
        or stats["preview"] != root["next"]
        or stats["mode"] != opts["mode"]
        or stats["contact"] != opts.get("contact", False)
        or stats["reserve"] != opts.get("reserve", 0)
        or stats["hold"] != 16
        or stats["reply_hold"] != 16
        or sum(r["stage"] == "grid" for r in probes) != WIDTH
        or len(probes) != len({q["action"] for q in probes})
        or len(probes) != stats["first_calls"]
        or stats["second_calls"] != n
        or stats["calls"] != n + len(probes)
        or not 0 <= stats["reused"] <= stats["calls"] <= BUDGET
        or stats["local_calls"] > (8 if opts["local"] else 0)
    ):
        raise ValueError("interval search contract changed")
    for q in probes:
        if (
            len({r["action"] for r in q["replies"]}) != len(q["replies"])
            or sum(not r["terminal"] for r in q["replies"]) != q["live_replies"]
        ):
            raise ValueError("different reply set")
    selected = [q for q in probes if q["replies"]]
    winner = next(q for q in probes if q["action"] == choice)
    if (
        selected
        and (
            winner not in selected
            or not np.isclose(winner["value"], select(selected)["value"])
            or (not winner["live_replies"] and any(q["live_replies"] for q in selected))
        )
    ) or (not selected and not all(q["terminal"] for q in probes)):
        raise ValueError("not the recorded winner")
    return winner


def measure(folder, row, sig, signature):
    i = row["index"]
    if row["split"] == "test":
        raise ValueError("development only")
    ref = read_probe(folder, row, sig)
    base_path = folder / RUN / f"branch-{i:04}.json"
    base = read(base_path)
    old = base["stats"]["next1"]
    world, p, ob = restore(row)
    shared = {}
    actions, stats = {}, {}
    for name, opts in METHODS.items():
        a, q = refine(world, p, seed_for("spatial-branch", i), shared=shared, **opts)
        check(name, q, a, row)
        if name == "next1" and (
            a != ref["actions"][name]
            or old["calls"] != q["calls"]
            or old["ticks"] != q["ticks"]
            or select(old["branches"])["second"] != q["second"]
        ):
            raise ValueError("baseline changed on replay")
        actions[name] = a
        stats[name] = q
    snap = world.snapshot("exact")
    more = {}
    for a in sorted(set(actions.values())):
        if str(a) in base["results"]:
            continue
        actor = legacy(folder / "inputs/legacy.pt")
        group = []
        for s in range(STREAMS):
            world.restore(snap)
            group.append(rollout(row, "ppo", s, world, p, ob, actor, a))
        more[str(a)] = group
    return dict(
        contract=signature,
        index=i,
        parent=digest(base_path),
        snapshot=row["state_hash"],
        episode=row["episode_seed"],
        phase=row["phase"],
        actions=actions,
        stats=stats,
        rollouts=more,
        distinct_calls=len(shared),
    )


def verify(folder, row, item, sig, signature):
    i = row["index"]
    base_path = folder / RUN / f"branch-{i:04}.json"
    base = read(base_path)
    stats = item["stats"]
    actions = item["actions"]
    if (
        row["split"] == "test"
        or item["contract"] != signature
        or item["index"] != i
        or item["episode"] != row["episode_seed"]
        or item["snapshot"] != row["state_hash"]
        or item["phase"] != row["phase"]
        or item["parent"] != digest(base_path)
        or base["contract"] != sig
        or base["snapshot"] != item["snapshot"]
        or set(actions) != set(METHODS)
        or set(stats) != set(METHODS)
        or actions["next1"] != base["actions"]["next1"]
        or set(item["rollouts"])
        != set(map(str, actions.values())) - set(base["results"])
        or item["distinct_calls"]
        != sum(v["calls"] - v["reused"] for v in stats.values())
    ):
        raise ValueError("different interval source or methods")
    groups = base["results"] | item["rollouts"]
    outcomes = {}
    for s in range(STREAMS):
        matches([g[s]["tokens"] for g in groups.values()])
    for k, a in actions.items():
        w = check(k, stats[k], a, row)
        outcomes[k] = aggregate_rollouts(groups[str(a)], a)
        outcomes[k].update(
            has_live_reply=int(bool(w["live_replies"])),
            predicted_first=w["first_raw"],
            planned_calls=stats[k]["calls"],
            changed_by_local=int(stats[k]["coarse"] != a),
        )
    return dict(
        index=i,
        episode=item["episode"],
        phase=item["phase"],
        actions=actions,
        values=outcomes,
        distinct_calls=item["distinct_calls"],
    )


def probe(task):
    folder, row, sig, signature = task
    path = folder / "interval-bank" / f"{row['index']:04}.json"
    if path.exists():
        verify(folder, row, read(path), sig, signature)
    else:
        item = measure(*task)
        verify(folder, row, item, sig, signature)
        write_json(path, item)
    return row["index"]


def report(folder, tasks, name):
    data = [
        verify(f, r, read(f / "interval-bank" / f"{r['index']:04}.json"), s, h)
        for f, r, s, h in tasks
    ]
    out = dict(
        roots=len(data),
        episodes=len({r["episode"] for r in data}),
        contract=tasks[0][-1],
        total_distinct_calls=sum(r["distinct_calls"] for r in data),
        methods={
            k: {
                m: float(np.mean([r["values"][k][m] for r in data]))
                for m in data[0]["values"][k]
            }
            for k in METHODS
        },
        differences={b + "-" + a: effect(data, a, b) for a, b in PAIRS},
    )
    write_json(folder / f"interval-effects-{name}.json", out)
    for k, v in out["differences"].items():
        print(k, v["disagree"], v["all"]["score_20"], v["all"]["survived_20"]["mean"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sig, signature = plan(a.folder)
    bank = read(a.folder / "snapshots.json")
    if a.start < 0 or a.count < 1 or len(bank) < a.start + a.count:
        raise ValueError("invalid root range")
    tasks = [
        (a.folder, r, sig, signature)
        for r in bank[a.start : a.start + a.count]
        if r["split"] != "test"
    ]
    if not tasks:
        raise ValueError("no development roots")
    now = time.monotonic()
    if not a.report:
        with workers(a.workers, force=True) as pool:
            for n, i in enumerate(bounded(pool, probe, tasks, a.workers), 1):
                if n == 1 or n % 5 == 0 or n == len(tasks):
                    print(n, len(tasks), i, round(time.monotonic() - now), flush=True)
    report(a.folder, tasks, f"{a.start}-{a.count}")
