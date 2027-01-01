"""Recompute planned clean-policy comparisons using only the public game tables.

A spatial comparison and a long-horizon comparison can share the very same
actors. Keep their namespaces separate and do not count such rows twice.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.spatial.stages import TARGETS

from .curves import read
from .freeze import ANALYSIS, PROTOCOL
from .panels import comparisons, pooled
from .protocol import panel
from .public_records import export, table
from .publish_panels import LABELS, check_selection
from .statistics import adoption, describe, paired_games, survival

CLEAN = ("fresh-p3", "fresh-p4", "fresh-spatial", "locked")
COUNTS = (
    "episode",
    "seed",
    "score",
    "train_seed",
    "drops",
    "ticks",
    "decisions",
    "waits",
    "illegal",
    "search_calls",
    "number_removed",
    "live_mass",
    "live_through",
    "total_mass",
    "first_cycle_mass",
)


def unpack(q):
    item = dict(q)
    for k in COUNTS:
        item[k] = int(q[k])
    if (
        min(item[k] for k in COUNTS) < 0
        or item["watermelon"] not in ("True", "False")
        or item["mode"] != "clean"
        or item["decisions"] != item["drops"]
        or item["waits"]
        or item["search_calls"]
        or not 0 <= item["live_mass"] <= item["first_cycle_mass"] <= item["total_mass"]
    ):
        raise ValueError("unexpected policy or mass")
    item["watermelon"] = q["watermelon"] == "True"
    for k in TARGETS:
        flags = [
            int(q[f"{k}_{flag}"]) if q[f"{k}_{flag}"] else None
            for flag in ("ready", "eligible", "held")
        ]
        for ix, t in enumerate(flags):
            limit = item["live_through"] if ix else item["drops"]
            if t is not None and (
                not 1 <= t <= limit
                or (ix and not (flags[ix - 1] and flags[ix - 1] <= t))
            ):
                raise ValueError("invalid milestone")
        item[k + "_live"] = int(flags[1] is not None)
        item[k + "_achieved"] = int(flags[2] is not None)
    return item


def reconstruct(data, rows):
    seeds = panel(PROTOCOL, data["panel"], replicate=data["replicate"])
    if (
        data["environment"] != digest_obj(seeds)
        or data["protocol"] != digest_obj(PROTOCOL)
        or data["analysis"] != digest_obj(ANALYSIS)
    ):
        raise ValueError("different panel definition")
    expected = {(m["tag"], m["train_seed"]): m["job"] for m in data["models"]}
    if (
        len(expected) != len(data["models"])
        or len(set(expected.values())) != len(expected)
        or len(rows) != data["games"]
        or len(rows) != len(expected) * len(seeds)
    ):
        raise ValueError("incorrect job or game count")
    groups = defaultdict(lambda: defaultdict(list))
    hashes = {}
    for raw in rows:
        r = unpack(raw)
        arm, s = r["tag"], r["train_seed"]
        g = groups[arm][s]
        if (
            expected.get((arm, s)) != r["job"]
            or r["episode"] != len(g)
            or len(g) >= len(seeds)
            or seeds[len(g)] != r["seed"]
            or hashes.setdefault(r["seed"], r["initial_hash"]) != r["initial_hash"]
        ):
            raise ValueError("mismatched episode, seed or initial position")
        g.append(r)
    return dict(groups)


def check_arm(block, summary):
    rows = pooled(block)
    stat = describe(rows)
    for key, val in stat.items():
        reported = summary["overall"][key]
        if key == "first_ci":
            # NormalDist.inv_cdf(.975) differs by one ULP between the two hosts.
            # Allow roundoff only for the Wilson endpoints, in probability units.
            if (
                not isinstance(reported, list)
                or len(reported) != 2
                or not 0 <= reported[0] <= reported[1] <= 1
                or any(
                    abs(a - b) > 2 * math.ulp(1.0)
                    for a, b in zip(val, reported, strict=True)
                )
            ):
                raise ValueError("changed summary first_ci")
        elif key != "latency_ms" and val != reported:
            raise ValueError(f"changed summary {key}")
    for unit, key in [("drops", "survival"), ("ticks", "survival_ticks")]:
        if survival(rows, unit) != summary[key]:
            raise ValueError(f"changed {key}")
    for target in TARGETS:
        stage = summary["stages"]["stages"][target]
        if (
            sum(r[target + "_live"] for r in rows) != stage["eligible"]
            or sum(r[target + "_achieved"] for r in rows) != stage["held"]
        ):
            raise ValueError("changed stage counts")
    # Public games contain a quantile for each game, not individual latencies.
    stat["latency_ms"] = summary["overall"]["latency_ms"]
    return stat


def paired_row(name, x, y, ref):
    base = describe(pooled(x))
    new = describe(pooled(y))
    results = {
        k: paired_games(x, y, k)
        for k in ("score", "drops", "ticks", "number_removed", "watermelon")
    }
    if any(ref["effects"][k] != val for k, val in results.items()):
        raise ValueError("changed paired uncertainty")
    r = results["score"]
    if ref["common"] is not None:
        for field in ("delta", "per_train_seed"):
            a, b = [ref["common"][k][field] for k in ("common", "tail")]
            values = (
                [(a, b, r[field])]
                if field == "delta"
                else zip(a, b, r[field], strict=True)
            )
            if any(not math.isclose(v + w, t, abs_tol=1e-9) for v, w, t in values):
                raise ValueError("common prefix and remaining scores do not sum")
    live = {
        k: paired_games(x, y, k)
        for k in ("W_live", "W_achieved", "WM_live", "WM_achieved", "WW_live")
    }
    out = {
        "pair": name,
        "training_seeds": r["n_train"],
        "environment_seeds": r["n_games"],
        "mean_base": base["mean"],
        "mean_new": new["mean"],
        "delta": r["delta"],
        "low": r["ci"][0],
        "high": r["ci"][1],
        "relative": r["relative"],
        "paired_d": r["paired_d"],
        "wins": r["wins"],
        "ties": r["ties"],
        "positive_training": sum(v > 0 for v in r["per_train_seed"]),
        "train_sd": r["train_sd"],
        "p10_base": base["p10"],
        "p10_new": new["p10"],
        "drops_delta": results["drops"]["delta"],
        "first_base": base["first_n"],
        "first_new": new["first_n"],
        "repeat_base": base["repeat_n"],
        "repeat_new": new["repeat_n"],
        "censored_base": base["censored"],
        "censored_new": new["censored"],
        "common_delta": ref["common"]["common"]["delta"] if ref["common"] else None,
        "tail_delta": ref["common"]["tail"]["delta"] if ref["common"] else None,
    }
    for k, t in live.items():
        out.update(
            {k + "_delta": t["delta"], k + "_low": t["ci"][0], k + "_high": t["ci"][1]}
        )
    return out


def arms(name):
    """Return base and alternative aliases, keeping the spatial seed count."""
    new, base, *suffix = name.split("-")
    return "-".join([base, *suffix]), "-".join([new, *suffix])


def audit(label, data, rows):
    if label not in CLEAN:
        raise ValueError("expected clean evaluation")
    check_selection(label, data)
    groups = reconstruct(data, rows)
    pairs = list(comparisons(groups))
    if (
        groups.keys() != data["arms"].keys()
        or {n for n, _, _ in pairs} != data["pairs"].keys()
    ):
        raise ValueError("unplanned arms or comparisons")
    statistics = {k: check_arm(b, data["arms"][k]) for k, b in groups.items()}
    results = []
    d = PROTOCOL["adoption"]
    for name, x, y in pairs:
        left, right = arms(name)
        if x != groups[left] or y != groups[right]:
            raise ValueError("different training subset or pair order")
        ref = data["pairs"][name]
        result = paired_row(name, x, y, ref)
        decisions = adoption(
            statistics[left],
            statistics[right],
            ref["effects"]["score"],
            latency=d["latency_ms"],
            relative=d["relative_score"],
            tolerance=d["maximum_regression"],
        )
        if any(payload != ref["criteria"][key] for key, payload in decisions.items()):
            raise ValueError("changed decision inputs")
        results.append(result)
    return results


def release(folder, label):
    data = read(folder / (label + ".json"))
    path = folder / (label + "-games.csv")
    if digest(path) != data["games_sha256"] or LABELS[label] != (
        data["panel"],
        data["replicate"],
    ):
        raise ValueError("table or panel changed")
    with path.open(encoding="utf8", newline="") as src:
        rows = audit(label, data, list(csv.DictReader(src)))
    export(folder / (label + "-contrasts.csv"), table(tuple(rows[0]), rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=CLEAN)
    parser.add_argument("--folder", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    release(args.folder, args.label)
