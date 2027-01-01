"""Audit paired saved continuations and publish root-level outcomes, without re-running play."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import cluster_mean

from .analyze import (
    MEASURES,
    PREDICTORS,
    analyze,
    matched,
    prediction,
    read,
    summarize_streams,
    validate,
)
from .config import StrategyConfig
from .diagnostics import snapshot_metrics
from .futures import HOLD, HORIZONS, LEGACY, STREAMS
from .safe_audit import effects, paired_delta, safe_actions

DRAWS = 10000
RARE_HASH = "869657db23104f4f0c79f91cb2cb02ac839fce9b8888000da86af60d5c0ed9b9"
FIELDS = (
    "index",
    "episode_seed",
    "state",
    "source",
    "phase",
    "split",
    "turn",
    "current_score",
    "max_kind",
    "occupancy",
    "clearance",
    "n",
    "large",
    "applicable",
    *PREDICTORS,
    "e_exact",
)
POLICIES = ("ppo", "score-greedy")


def check_path(root, sample):
    tokens = sample["tokens"]
    actions = sample["actions"]
    if (
        not tokens
        or len(tokens) != len(actions)
        or tokens[:2] != [root["current"], root["next"]][: len(tokens)]
        or any(type(n) is not int or not 0 <= n < 5 for n in tokens)
        or any(type(n) is not int or not 0 <= n < 512 for n in actions)
    ):
        raise ValueError("invalid drop sequence or public queue")
    prev = None
    for q in sample["outcomes"]:
        if (
            q["drops"] != min(q["horizon"], len(actions))
            or (q["survived"] and (q["drops"] != q["horizon"] or q["censored"]))
            or (not q["survived"] and q["drops"] < len(actions))
            or q["ticks"] < q["drops"]
            or any(q[field] < 0 for field in (*MEASURES, "ticks", "drops"))
        ):
            raise ValueError("invalid horizon accounting")
        if prev is not None:
            for field in ("ticks", "drops", *MEASURES, "censored"):
                if not prev["survived"] and q[field] != prev[field]:
                    raise ValueError("post-terminal drift")
                if field != "survived" and q[field] < prev[field]:
                    raise ValueError("cumulative outcome decreased")
        prev = q
    if not prev or prev["drops"] != len(tokens):
        raise ValueError("incomplete trajectory")
    return tokens


def common_streams(root, groups):
    """Use the longest observed prefix. The shortest game may end before a mismatch."""
    if len(groups) < 2 or any(len(g) != STREAMS for g in groups):
        raise ValueError("missing streams")
    total = 0
    for i, plays in enumerate(zip(*groups, strict=True)):
        if any(q["stream"] != i for q in plays):
            raise ValueError("shuffled stream")
        rows = [check_path(root, q) for q in plays]
        longest = max(rows, key=len)
        if any(u != longest[: len(u)] for u in rows):
            raise ValueError("future token mismatch")
        total += sum(map(len, rows)) - len(longest)
    return total


def partitions(roots, rare):
    assignment = {}
    for i, r in enumerate(roots):
        seed = r["episode_seed"]
        if (
            r["index"] != i
            or r["split"] not in {"train", "val", "test"}
            or assignment.setdefault(seed, r["split"]) != r["split"]
        ):
            raise ValueError("invalid parent episode split")
    if any(r["index"] != i or r["split"] != "diagnostic" for i, r in enumerate(rare)):
        raise ValueError("invalid enriched panel")
    states = [r["state_hash"] for r in (*roots, *rare)]
    if len(set(states)) != len(states):
        raise ValueError("duplicate snapshot")
    selected = {r["episode_seed"] for r in rare}
    return assignment, selected


def audit(folder, rare_only=False):
    meta = read(folder / "source-manifest.json")
    if (
        digest(folder / "snapshots.json") != meta["snapshots"]
        or digest(folder / "baseline/high-stage.json") != RARE_HASH
        or meta["actor"] != LEGACY
        or meta["streams"] != STREAMS
        or meta["hold_ticks"] != HOLD
        or meta["horizons"] != list(HORIZONS)
    ):
        raise ValueError("snapshot version mismatch")
    bank = read(folder / "snapshots.json")
    high = read(folder / "baseline/high-stage.json")
    assignment, selected = partitions(bank, high)
    if len(assignment) != meta["episodes"] or len(bank) != 1000:
        raise ValueError("short source panel")
    if Counter(r["episode_seed"] for r in high) != Counter({s: 2 for s in selected}):
        raise ValueError("unpaired high states")
    overlap = Counter(assignment.get(k, "outside") for k in selected)
    print("archived high games by regular bank partition", dict(overlap), flush=True)
    if rare_only:
        data = [read(folder / f"baseline/high-{key}.json") for key in POLICIES]
        if any(len(v) != len(high) for v in data):
            raise ValueError("incomplete rare continuations")
        for ix, values in enumerate(data):
            step = 40 if ix else len(high)
            for i in range(0, len(high), step):
                shard = values[i : i + step]
                if len({q["contract"] for q in shard}) != 1:
                    raise ValueError("changed shard")
        return (
            high,
            [snapshot_metrics(q) for q in high],
            data,
            [],
            set(assignment),
            dict(
                streams=STREAMS,
                high_source=RARE_HASH,
                stream_offset=1000000,
                common_source=meta["snapshots"],
                actor=LEGACY,
                overlap=dict(overlap),
                files={
                    key: digest(folder / f"baseline/high-{key}.json")
                    for key in POLICIES
                },
            ),
        )
    metrics = read(folder / "static.json")
    for i, (r, m) in enumerate(zip(bank, metrics, strict=True)):
        if (
            m["state"] != r["state_hash"]
            or m["index"] != i
            or any(
                m[k] != r[k]
                for k in (
                    "split",
                    "phase",
                    "episode_seed",
                    "source",
                    "turn",
                    "max_kind",
                )
            )
            or m["current_score"] != r["score"]
        ):
            raise ValueError("unmatched static state")
    source = digest_obj(
        {
            k: meta[k]
            for k in (
                "version",
                "native",
                "source_code",
                "profile",
                "actor",
                "streams",
                "hold_ticks",
                "horizons",
                "histories",
            )
        }
    )
    manifest = read(folder / "branches/manifest.json")
    spec = manifest["spec"]
    if (
        manifest["signature"] != digest_obj(spec)
        or spec["settings"] != StrategyConfig().as_dict()
        or spec["source"] != meta["snapshots"]
        or spec["g_width"] != 64
        or any(spec[k] != meta[k] for k in ("native", "actor", "profile", "streams"))
    ):
        raise ValueError("different search experiment")
    data = [
        [read(folder / key / f"{i:04}.json") for i in range(len(bank))]
        for key in POLICIES
    ]
    if any(q["source"] != source for row in data for q in row):
        raise ValueError("different rollout source")
    branches = [read(folder / "branches" / f"{i:04}.json") for i in range(len(bank))]
    for r, q in zip(bank, branches, strict=True):
        if (
            q["contract"] != manifest["signature"]
            or q["snapshot"] != r["state_hash"]
            or len(q["trial"]["options"]) != 64
            or q["trial"]["calls"] != 64
        ):
            raise ValueError("unmatched greedy trial")
    return (
        bank,
        metrics,
        data,
        branches,
        selected,
        dict(
            source=meta,
            signature=source,
            search=manifest["signature"],
            static=digest(folder / "static.json"),
            overlap=dict(overlap),
            files={
                k: digest_obj([digest_obj(q) for q in rows])
                for k, rows in zip(
                    (*POLICIES, "branches"), [*data, branches], strict=True
                )
            },
            parity=read(folder / "parity.json"),
        ),
    )


def rows_for(roots, metrics, data, branches, outside):
    comparisons = 0
    rows, pairs = [], []
    for i, (r, m) in enumerate(zip(roots, metrics, strict=True)):
        row = {k: m[k] for k in FIELDS}
        row["shared_episode_seed"] = r["episode_seed"] in outside
        groups = []
        for key, items in zip(POLICIES, data, strict=True):
            if items[i].get("index", i) != i:
                raise ValueError("out-of-order future")
            g = validate(items[i], r)
            groups.append(g)
            means = summarize_streams(g)
            for j, h in enumerate(HORIZONS):
                for field in ("ticks", "drops", "censored"):
                    means[f"{field}_{h}"] = float(
                        np.mean([q["outcomes"][j][field] for q in g])
                    )
            row.update({f"{key}_{k}": v for k, v in means.items()})
        if branches:
            rec = branches[i]
            trial = rec["trial"]
            choice = safe_actions(trial)
            delta = paired_delta(rec, STREAMS)
            if trial["g0"] == trial["g1"]:
                if rec["outcomes"]:
                    raise ValueError("unexpected tie replay")
            else:
                groups.extend(rec["outcomes"][q] for q in ("g0", "g1"))
            row.update(
                {
                    k: choice[k]
                    for k in ("g0", "g1", "live", "g0_terminal", "g1_terminal")
                }
            )
            row.update({f"g1_minus_g0_{k}": v for k, v in delta.items()})
            pairs.append(dict(episode=r["episode_seed"], delta=delta))
        comparisons += common_streams(r, groups)
        rows.append(row)
    return rows, pairs, comparisons


def select(items, indices):
    return [items[i] for i in indices]


def summarize(folder, roots, metrics, data, pairs, rows, indices, *, heldout=False):
    chosen = select(roots, indices)
    features = select(metrics, indices)
    groups = [q["episode_seed"] for q in chosen]
    out = {}
    for key, items in zip(POLICIES, data, strict=True):
        raw = analyze(
            chosen,
            features,
            select(items, indices),
            draws=DRAWS,
            panel="test" if any(r["split"] == "test" for r in chosen) else "val",
        )
        if heldout:
            # Only training games enter the fit. Evaluate the fixed model on the named subset.
            relevant = [i for i, r in enumerate(roots) if r["split"] == "train"] + list(
                indices
            )
            block = select(rows, relevant)
            targets = {
                field: np.array([r[f"{key}_{field}"] for r in block])
                for field in raw["means"]
            }
            raw["prediction"] = prediction(select(metrics, relevant), targets, "test")
        out[key] = raw
    selected = select(rows, indices)
    out["ppo_minus_greedy"] = {
        k: cluster_mean(
            groups,
            [q["ppo_" + k] - q["score-greedy_" + k] for q in selected],
            draws=DRAWS,
        )
        for k in out["ppo"]["means"]
    }
    if pairs:
        out["g1_minus_g0_all"] = effects(select(pairs, indices), DRAWS)
        out["g1_minus_g0_disagree"] = matched(folder, chosen, features, DRAWS)
    return out


def generate(folder, output, rare_only=False):
    roots, metrics, data, branches, other, receipt = audit(folder, rare_only)
    rows, pairs, comparisons = rows_for(roots, metrics, data, branches, other)
    report = dict(
        inputs=receipt,
        checked_token_values=comparisons,
        checked_stream_groups=STREAMS * len(roots),
        draws=DRAWS,
    )
    if rare_only:
        sets = {
            "all_high": range(len(roots)),
            "unique_high": [
                i for i, q in enumerate(rows) if not q["shared_episode_seed"]
            ],
        }
    else:
        test = [i for i, q in enumerate(rows) if q["split"] == "test"]
        sets = {
            "development": [i for i, q in enumerate(rows) if q["split"] != "test"],
            "test": test,
            "unique_test": [i for i in test if not rows[i]["shared_episode_seed"]],
            "pooled": range(len(roots)),
        }
    for name, ix in sets.items():
        print(name, len(ix), flush=True)
        report[name] = summarize(
            folder,
            roots,
            metrics,
            data,
            pairs,
            rows,
            ix,
            heldout=name in {"test", "unique_test"},
        )
    stem = "static-high" if rare_only else "static"
    csv = output / (stem + "-roots.csv")
    export(csv, table(tuple(rows[0]), rows))
    report["roots_sha256"] = digest(csv)
    export(output / (stem + ".json"), report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    parser.add_argument("--high", action="store_true")
    args = parser.parse_args()
    generate(args.folder, args.output, args.high)


if __name__ == "__main__":
    main()
