"""Join development-only proposal tests at constant public search budgets.

Each distinct first action has exactly one measured result per root and
continuation stream. Unlike wall and motion coverage diagnostics, the rows
here include the actual frozen PPO rollouts after that first action.
"""

import argparse
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, subset, table

from . import interval_bench, kind_bench, reply_bench
from .compare_next import effect
from .futures import STREAMS
from .next_bench import read
from .next_search import BUDGET, WIDTH

METRICS = tuple(
    f"{name}_{h}"
    for h in (1, 5, 20)
    for name in ("score", "survived", "high_gain", "longest_chain", "clears")
)
TRIALS = (*interval_bench.METHODS, "next1_r", "interval_r", "conditional")
PAIRS = (
    *interval_bench.PAIRS,
    ("next1", "next1_r"),
    ("interval", "interval_r"),
    ("next1", "interval_r"),
    ("next1", "conditional"),
)


def merge(first, second, kind):
    identity = ("index", "episode", "phase")
    if any(subset(q, identity) != subset(first, identity) for q in (second, kind)):
        raise ValueError("mismatched board")
    actions = {}
    values = {}
    calls = {}
    by_action = {}

    def add(key, row, source, budget):
        a = row["actions"][source]
        z = subset(row["values"][source], METRICS)
        if (
            a not in range(512)
            or not WIDTH <= budget <= BUDGET
            or a in by_action
            and by_action[a] != z
            or key in actions
            and (actions[key] != a or calls[key] != budget)
            or z["survived_1"] not in (0, 1)
            or not 0 <= z["survived_20"] <= z["survived_5"] <= z["survived_1"]
            or not 0 <= z["score_1"] <= z["score_5"] <= z["score_20"]
        ):
            raise ValueError("incompatible decision, cost or continuation")
        by_action[a] = z
        actions[key], values[key], calls[key] = a, z, budget

    for k in interval_bench.METHODS:
        add(k, first, k, first["values"][k]["planned_calls"])
    for k in reply_bench.TREATMENTS:
        add(k, second, k, calls[k])
        add(k + "_r", second, k + "_r", calls[k])
    add("next1", kind, "base", kind["calls"])
    add("conditional", kind, "conditional", kind["calls"])
    return dict(**subset(first, identity), actions=actions, values=values, calls=calls)


def long_form(rows):
    if not rows or len({q["index"] for q in rows}) != len(rows):
        raise ValueError("duplicate or missing boards")
    return [
        dict(
            **subset(q, ("index", "episode", "phase")),
            method=k,
            action=q["actions"][k],
            calls=q["calls"][k],
            **q["values"][k],
        )
        for q in rows
        for k in TRIALS
    ]


def measure(folder, count):
    sig, contract = interval_bench.plan(folder)
    board = read(folder / "snapshots.json")
    if not 1 <= count <= len(board):
        raise ValueError("invalid count")
    roots = [q for q in board[:count] if q["split"] != "test"]
    replies = read(folder / f"reply-effects-{count}.json")
    condition = read(folder / f"kind-{count}.json")

    def code(k):
        return digest(Path(__file__).with_name(k + ".py"))

    if replies["contract"] != digest_obj(
        [contract, code("reply_bench"), code("reply_proposals")]
    ) or condition["revision"] != {
        k: code(k) for k in ("kind_bench", "conditional_value", "next_search", "batch")
    }:
        raise ValueError("changed proposal implementation")
    rows = []
    for r, y, z in zip(roots, replies["rows"], condition["rows"], strict=True):
        item = read(folder / "interval-bank" / f"{r['index']:04d}.json")
        current = interval_bench.verify(folder, r, item, sig, contract)
        rows.append(merge(current, y, z))
    if digest_obj(replies["summary"]) != digest_obj(
        reply_bench.report(replies["rows"])
    ) or digest_obj(condition["summary"]) != digest_obj(
        kind_bench.summarize(condition["rows"])
    ):
        raise ValueError("inconsistent study summaries")
    return (
        rows,
        dict(
            interval=contract,
            reply=replies["contract"],
            conditional=condition["revision"],
        ),
        replies["summary"],
        condition["summary"],
    )


def publish(folder, out):
    rows, ids, replies, conditional = measure(folder, 1000)
    full = read(folder / "interval-effects-0-1000.json")
    if (len(rows), len({q["episode"] for q in rows}), full["contract"]) != (
        840,
        210,
        ids["interval"],
    ):
        raise ValueError("wrong panel")
    summary = {
        k: {v: float(np.mean([q["values"][k][v] for q in rows])) for v in METRICS}
        | dict(calls=float(np.mean([q["calls"][k] for q in rows])))
        for k in TRIALS
    }
    pairs = {b + "-" + a: effect(rows, a, b) for a, b in PAIRS}
    for k, v in full["differences"].items():
        if pairs[k]["disagree"] != v["disagree"] or any(
            pairs[k]["all"][m] != v["all"][m] for m in METRICS
        ):
            raise ValueError("changed interval effects")
    if pairs["conditional-next1"] != conditional["root_effect"] or any(
        pairs[a + "_r-" + a] != replies[a]["effect"] for a in replies
    ):
        raise ValueError("inconsistent paired contrast")
    public = long_form(rows)
    dest = out / "proposal-development.csv"
    export(dest, table(tuple(public[0]), public))
    export(
        dest.with_suffix(".json"),
        dict(
            rows_sha256=digest(dest),
            methods=summary,
            contrasts=pairs,
            inputs=ids,
            roots=len(rows),
            episodes=full["episodes"],
            streams=STREAMS,
            reply_counts={k: v["counts"] for k, v in replies.items()},
            conditional=conditional,
            scope="Development only. Compare first actions then follow the same frozen PPO for all subsequent decisions. Paired by original game. Exploratory nominal intervals.",
        ),
    )
    for label, r in pairs.items():
        print(
            label, r["disagree"], r["all"]["score_20"], r["all"]["survived_20"]["mean"]
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = cli.parse_args()
    publish(args.folder, args.out)
