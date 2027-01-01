"""Release the entire independent tie panel or fail before displaying estimates."""

import argparse
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired
from planning.state import seed_for

from .next_bench import read
from .tie_trials import ARMS, CUTOFFS, PLAN, TURNS, N, design, read_case

METRICS = (
    *(f"points_{n}" for n in CUTOFFS),
    "alive20",
    "score",
    "drops",
    "watermelon",
    "clear",
)
PAIRS = (
    ("live", "tie"),
    ("tie", "commit"),
    ("tie", "next"),
    ("live", "next"),
    ("unchanged", "tie"),
    ("unchanged", "next"),
    ("unchanged", "live"),
)


def row(q):
    reached = q["root"] is not None
    plans = q["plans"] if reached else {}
    tie = reached and plans["tie"] != plans["live"]
    i = q["turn"] - 1
    r = {
        "index": q["index"],
        "seed": q["seed"],
        "turn": q["turn"],
        "reached": int(reached),
        "changed_tie": int(tie),
        "preview": q.get("preview"),
        "calls": q["stats"]["calls"] if reached else 0,
        "prefix_score": q["arms"]["unchanged"]["prior"],
    }
    for name in ARMS:
        obj = q["arms"][name if reached else "unchanged"]
        acts = obj["actions"]
        r[name + "_a"] = acts[i] if reached else None
        r[name + "_b"] = acts[i + 1] if i + 1 < len(acts) else None
        values = dict(zip([f"points_{k}" for k in CUTOFFS], obj["raw"], strict=True))
        for metric in METRICS:
            r[name + "_" + metric] = values[metric] if metric in values else obj[metric]
    return r


def validate(records, seeds):
    if len(records) != N or len(seeds) != N or len(set(seeds)) != N:
        raise ValueError("complete assigned cohort required")
    for i, r in enumerate(records):
        if (
            r["seed"] != seeds[i]
            or r["index"] != i
            or r["turn"] != TURNS[i % len(TURNS)]
            or r["reached"] not in (0, 1)
            or r["changed_tie"] not in (0, 1)
            or r["changed_tie"] != int(r["tie_a"] != r["live_a"])
            or r["tie_a"] != r["commit_a"]
            or r["tie_points_1"] != r["live_points_1"]
        ):
            raise ValueError("different cohort or decision rule")
        if not r["reached"]:
            if (
                r["calls"]
                or r["preview"] is not None
                or r["changed_tie"]
                or r["unchanged_drops"] >= r["turn"]
            ):
                raise ValueError("ineligible seed was replaced")
        elif (
            not 16 <= r["calls"] <= 64
            or r["preview"] not in range(5)
            or r["unchanged_drops"] < r["turn"]
        ):
            raise ValueError("bad timing or budget")
        if r["changed_tie"] and (r["tie_a"] != r["next_a"] or r["commit_b"] is None):
            raise ValueError("changed tie did not use the ranked branch")
        same = {}
        for name in ARMS:
            key = (r[name + "_a"], r[name + "_b"])
            values = tuple(r[name + "_" + k] for k in METRICS)
            points = values[: len(CUTOFFS)]
            drops = r[name + "_drops"]
            gain = r[name + "_score"] - r["prefix_score"]
            if (
                not r["reached"]
                and (key != (None, None) or any(points))
                or r["reached"]
                and key[0] not in range(512)
                or drops < 1
                or int(drops >= r["turn"]) != r["reached"]
                or (key[1] is not None) != (drops > r["turn"])
                or key[1] is not None
                and key[1] not in range(512)
                or r[name + "_alive20"] != int(drops >= r["turn"] + 20)
                or points[0] < 0
                or points != tuple(sorted(points))
                or gain < points[-1]
                or any(
                    drops < r["turn"] + k and v != gain
                    for k, v in zip(CUTOFFS, points, strict=True)
                )
                or same.setdefault(key, values) != values
            ):
                raise ValueError("inconsistent continuation")
        if not r["changed_tie"] and (
            r["tie_b"] != r["live_b"] or r["tie_b"] != r["commit_b"]
        ):
            raise ValueError("intervention outside assigned ties")


def compare(block, x, y):
    if not block:
        return None
    return {
        metric: paired(*[[r[a + "_" + metric] for r in block] for a in (x, y)])
        for metric in METRICS
    }


def report(rows, seeds):
    validate(rows, seeds)
    eligible = [r for r in rows if r["reached"]]
    changed = [r for r in rows if r["changed_tie"]]
    results = {b + "-" + a: compare(rows, a, b) for a, b in PAIRS}
    primary = results["tie-live"]["points_20"]
    return {
        "assigned": N,
        "reached": len(eligible),
        "changed": len(changed),
        "earlier_losses": N - len(eligible),
        "mean_calls_when_reached": float(np.mean([q["calls"] for q in eligible]))
        if eligible
        else None,
        "second_matches": sum(r["tie_b"] == r["commit_b"] for r in changed),
        "primary": primary,
        "positive": primary["ci"][0] > 0,
        "overall": results,
        "means": {
            name: {
                k: float(np.mean([r[name + "_" + k] for r in rows])) for k in METRICS
            }
            for name in ARMS
        },
        "tie_cases": {b + "-" + a: compare(changed, a, b) for a, b in PAIRS},
        "by_turn": {
            str(turn): {
                "n": N // len(TURNS),
                "reached": sum(q["reached"] for q in rows if q["turn"] == turn),
                "changed": sum(q["changed_tie"] for q in rows if q["turn"] == turn),
                "paired": compare(
                    [q for q in rows if q["turn"] == turn], "live", "tie"
                ),
            }
            for turn in TURNS
        },
    }


def publish(folder, out):
    tasks = design(folder)
    cfg = read(PLAN)
    seeds = [seed_for(cfg["seed_domain"], i) for i in range(N)]
    records = [row(read_case(t)) for t in tasks]
    summary = report(records, seeds)
    dest = out / "next-ties.csv"
    export(dest, table(tuple(records[0]), records))
    export(
        dest.with_suffix(".json"),
        dict(
            **summary,
            rows_sha256=digest(dest),
            config=digest_obj(cfg),
            signature=tasks[0][1],
            scope="One preassigned decision per start. Final outcomes include the prefix. Early losses contribute zero to the primary difference. Only the all-start 20-drop tie minus live comparison is primary. All other intervals are descriptive.",
        ),
    )
    print("assigned", N, "reached", summary["reached"], "changed", summary["changed"])
    print("primary", summary["primary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.folder, args.out)
