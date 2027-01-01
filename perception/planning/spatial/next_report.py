"""Publish the 840 development decisions with a separate retrospective fallback.

Every action used below already has a measured rollout. The fallback is evaluated
only at a root where all sixteen original proposals were terminal. It cannot see
the remaining sixteen entries of the shuffled 64-bin control or its outcome.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.state import seed_for

from .compare_next import ALL, aggregate_rollouts, effect, probes
from .next_bench import RUN, read
from .next_search import BUDGET, WIDTH, select
from .search import DEFAULT, SCALE


def fallback(trial, stats, index, enabled):
    """Return the safe choice within the unspent budget. Preserve pre-shuffled ties."""
    if (
        stats["first_live"]
        or stats["calls"] != WIDTH
        or stats["first_candidates"] != WIDTH
    ):
        raise ValueError("fallback called outside all-terminal initial list")
    grid = np.linspace(0, 511, BUDGET).round().astype(int).tolist()
    rng = np.random.default_rng(
        seed_for("spatial-tie", seed_for("spatial-branch", index))
    )
    rng.shuffle(grid)
    if grid != trial["options"]:
        raise ValueError("different order")
    remaining = BUDGET - stats["calls"]
    alive = [i for i in range(remaining) if not trial["terminal"][i]]
    if not alive:
        return None

    def rank(i):
        return trial["raw"][i] / SCALE + (
            DEFAULT.potential_scale * trial["e"][i] if enabled else 0.0
        )

    return grid[max(alive, key=rank)]


def annotate(folder, row):
    index = row["index"]
    saved = read(folder / RUN / f"branch-{index:04d}.json")
    trial = read(folder / "branches" / f"{index:04}.json")["trial"]
    for arm in ALL:
        if row["values"][arm]["survived_1"] not in (0, 1):
            raise ValueError("inconsistent survival across futures")
    row["live64"] = BUDGET - sum(trial["terminal"])
    row["trace"] = {}
    for label in ("next0", "next1"):
        info = saved["stats"][label]
        selected = select(info["branches"])
        live = bool(row["values"][label]["survived_1"])
        if live != bool(info["first_live"]) or live == selected["terminal"]:
            raise ValueError("first survival forecast differed from replay")
        followup = label + "_fallback"
        a = row["actions"][label]
        calls = row["calls"][label]
        alternative = None
        if not live:
            alternative = fallback(trial, info, index, label == "next1")
            calls = BUDGET
            if alternative is not None:
                a = alternative
        if str(a) not in saved["results"]:
            raise ValueError("fallback rollout not recorded")
        row["calls"][followup] = calls
        row["actions"][followup] = a
        row["values"][followup] = aggregate_rollouts(saved["results"][str(a)], a)
        row["trace"][label] = dict(
            live16=info["first_live"],
            replies=selected["replies"],
            surviving_replies=selected["live_replies"],
        )
        if (
            row["values"][followup]["survived_1"]
            != float(live or alternative is not None)
            or calls > BUDGET
        ):
            raise ValueError("invalid rescue")
    return row


def kind(row):
    trace = row["trace"]["next1"]
    live = trace["live16"]
    if row["trace"]["next0"]["live16"] != live:
        raise ValueError("different first proposals")
    if not live:
        return "missed" if row["live64"] else "both_failed"
    if not row["live64"]:
        return "next_only"
    return "reply_survives" if trace["surviving_replies"] else "no_live_reply"


def flatten(row):
    result = {k: row[k] for k in ("index", "episode", "phase", "live64")}
    result["case"] = kind(row)
    for name, action in row["actions"].items():
        result[name + "_action"] = action
        result[name + "_calls"] = row["calls"].get(name, BUDGET)
        result.update(
            {name + "_" + k: v for k, v in row["trace"].get(name, {}).items()}
        )
        result.update({name + "_" + k: v for k, v in row["values"][name].items()})
    return result


def publish(folder, out):
    item = probes(folder, 1000)
    if (item["roots"], item["episodes"]) != (840, 210):
        raise ValueError("development subset changed")
    data = [annotate(folder, r) for r in item.pop("rows")]
    cases = Counter(map(kind, data))
    separate = {}
    for a in ("next0", "next1"):
        b = a + "_fallback"
        separate[b] = dict(
            contrast=effect(data, a, b),
            mean_calls=float(np.mean([q["calls"][b] for q in data])),
            changed=[q["index"] for q in data if q["actions"][a] != q["actions"][b]],
        )
    public = [flatten(q) for q in data]
    filename = out / "next-development.csv"
    export(filename, table(tuple(public[0]), public))
    export(
        out / "next-development.json",
        dict(
            **item,
            rows_sha256=digest(filename),
            fallback=separate,
            cases=cases,
            interpretation="Development only. No held-out episodes. The additional shuffled 48 probes are a post hoc analysis from existing trials. Calls include repeated bins.",
        ),
    )
    print(cases)
    for label, q in separate.items():
        print(label, q["changed"], q["mean_calls"], q["contrast"]["all"]["score_20"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    opts = parser.parse_args()
    publish(opts.folder, opts.out)
