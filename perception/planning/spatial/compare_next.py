"""Joint diagnostics for G0/G1, their survival filters and matched NEXT searches."""

import argparse
from pathlib import Path

import numpy as np

from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import cluster_mean
from planning.state import seed_for

from .compare_search import aggregate, check, matched
from .futures import STREAMS
from .next_bench import ARMS, RUN, read, setup
from .next_search import BEAM, BUDGET, CHILDREN, PRIOR, WIDTH, select
from .safe_audit import HORIZONS, safe_actions

ALL = ("g0", "g1", *ARMS)
PAIRS = (
    ("g0", "g0_safe"),
    ("g1", "g1_safe"),
    ("g0_safe", "g1_safe"),
    ("g0_safe", "next0"),
    ("g1_safe", "next1"),
    ("next0", "next1"),
)


def verify_choice(item, action, preview):
    if (
        item["preview"] != preview
        or not 1 <= item["first_candidates"] <= WIDTH
        or not 0 <= item["beam"] <= BEAM
    ):
        raise ValueError("public NEXT or proposal budget mismatch")
    branches = item["branches"]
    if not 1 <= len(branches) <= BEAM or len({q["action"] for q in branches}) != len(
        branches
    ):
        raise ValueError("invalid beam")
    total = item["first_candidates"]
    for b in branches:
        total += b["replies"]
        no_moves = b["terminal"]
        if (
            not (0 <= b["live_replies"] <= b["replies"] <= CHILDREN)
            or (no_moves != (b["second"] is None))
            or (
                not no_moves
                and (
                    not 0 <= b["second"] < 512
                    or not np.isclose(
                        b["value"], PRIOR * b["first"] + (1 - PRIOR) * b["cumulative"]
                    )
                )
            )
            or no_moves
            and (item["first_live"] != 0 or b["replies"])
        ):
            raise ValueError("bad continuation")
    if (
        total != item["calls"]
        or total != item["simulations"]
        or total > BUDGET
        or select(branches)["action"] != action
    ):
        raise ValueError("selection or call count changed")


def verify_game(folder, arm, i, sig, old):
    if arm in ("g0", "g1"):
        return check(folder, arm, i, old["spec"], old["signature"])
    path = folder / RUN / f"{arm}-{i:03}.json"
    q = read(path)
    n = q["drops"]
    if (
        q["contract"] != sig
        or q["arm"] != arm
        or i != q["episode"]
        or q["seed"] != seed_for("spatial-search-game-v1", i)
        or not 0 < n <= 200000
        or q["terminal"] == q["censored"]
        or q["clears"] != len(q["removed"])
        or q["top"] != bool(q["created"])
        or not len(q["tokens"]) == len(q["stats"]) == len(q["actions"]) == n
        or not all(0 <= a < 512 for a in q["actions"])
    ):
        raise ValueError("game mismatch")
    if arm.endswith("_safe"):
        base = check(folder, arm[:2], i, old["spec"], old["signature"])
        end = base["drops"] - 1
        if (
            q["reused"] != end
            or q["original_sha256"] != base["sha256"]
            or q["actions"][:end] != base["actions"][:end]
            or n <= end
            or not q["stats"][end][arm[:2] + "_terminal"]
        ):
            raise ValueError("invalid prefix")
        for k, (a, r) in enumerate(zip(q["actions"], q["stats"], strict=True)):
            if k < end:
                if r != base["stats"][k] | dict(reused=True):
                    raise ValueError("cached comparison changed")
            elif (
                a != r[arm] or (k < n - 1 and r["all_terminal"]) or r["calls"] != BUDGET
            ):
                raise ValueError("invalid safe decision")
    else:
        for j, (a, r) in enumerate(zip(q["actions"], q["stats"], strict=True)):
            preview = q["tokens"][j + 1] if j < n - 1 else r["preview"]
            verify_choice(r, a, preview)
    q["sha256"] = digest(path)
    return q


def matches(items):
    longest = max(items, key=len)
    if any(q != longest[: len(q)] for q in items):
        raise ValueError("unpaired public prefix")


def games(folder, n):
    sig, old = setup(folder)
    rows = {a: [verify_game(folder, a, i, sig, old) for i in range(n)] for a in ALL}
    for i in range(n):
        matches([qs[i]["tokens"] for qs in rows.values()])
    results = {}
    for arm, qs in rows.items():
        stats = aggregate(qs)
        stats.update(
            reused_drops=sum(r.get("reused", 0) for r in qs),
            live_prefix_verified=True,
            actual_call_count=sum(
                s["calls"] for r in qs for s in r["stats"] if not s.get("reused")
            ),
            mean_logical_calls=stats["simulation_calls_per_drop"],
        )
        if arm in ARMS:
            stats.update(
                two_created=sum(len(r["created"]) >= 2 for r in qs),
                after_clear={
                    str(h): [v for r in qs for v in r["survived_after"][str(h)]]
                    for h in (2, 10)
                },
            )
        if arm.startswith("next"):
            winners = [select(s["branches"]) for r in qs for s in r["stats"]]
            stats["mean_live_reply_fraction"] = float(
                np.mean(
                    [b["live_replies"] / b["replies"] for b in winners if b["replies"]]
                )
            )
        results[arm] = stats
    return dict(
        contract=sig,
        episodes=n,
        arms=results,
        differences={b + "-" + a: matched(rows, a, b, n) for a, b in PAIRS},
    )


def aggregate_rollouts(samples, action):
    if [q["stream"] for q in samples] != list(range(STREAMS)) or any(
        q["actions"][0] != action
        or tuple(j["horizon"] for j in q["outcomes"]) != HORIZONS
        for q in samples
    ):
        raise ValueError("missing or inconsistent rollout")
    return {
        f"{key}_{h}": float(np.mean([s["outcomes"][i][key] for s in samples]))
        for i, h in enumerate(HORIZONS)
        for key in ("score", "survived", "clears", "longest_chain", "high_gain")
    }


def read_probe(folder, root, sig):
    i = root["index"]
    record = read(folder / RUN / f"branch-{i:04}.json")
    origin = folder / "branches" / f"{i:04}.json"
    base = read(origin)
    if (
        root["split"] == "test"
        or record["contract"] != sig
        or record["index"] != i
        or record["episode"] != root["episode_seed"]
        or record["snapshot"] != root["state_hash"]
        or record["phase"] != root["phase"]
        or record["base_sha256"] != digest(origin)
        or set(record["actions"]) != set(ALL)
    ):
        raise ValueError("different root")
    choices = safe_actions(base["trial"])
    for k in ALL:
        if k in choices:
            if record["actions"][k] != choices[k]:
                raise ValueError("safe choice differed")
        else:
            verify_choice(record["stats"][k], record["actions"][k], root["next"])
    result = record["results"]
    if set(result) != {str(v) for v in record["actions"].values()}:
        raise ValueError("unaccounted actions")
    for i in range(STREAMS):
        matches([r[i]["tokens"] for r in result.values()])
    scores = {
        k: aggregate_rollouts(result[str(a)], a) for k, a in record["actions"].items()
    }
    return dict(
        index=root["index"],
        episode=root["episode_seed"],
        phase=root["phase"],
        actions=record["actions"],
        values=scores,
        calls={k: r["calls"] for k, r in record["stats"].items()},
    )


def effect(data, a, b):
    different = [r for r in data if r["actions"][a] != r["actions"][b]]

    def estimate(rows, key):
        return cluster_mean(
            [r["episode"] for r in rows],
            [r["values"][b][key] - r["values"][a][key] for r in rows],
        )

    deltas = {k: estimate(data, k) for k in data[0]["values"][a]}
    danger = [r for r in data if r["phase"] == "danger"]
    return dict(
        disagree=len(different),
        all=deltas,
        disagree_score_20=estimate(different, "score_20"),
        danger_score_20=estimate(danger, "score_20"),
        danger_survival_20=estimate(danger, "survived_20"),
    )


def probes(folder, n):
    sig, _ = setup(folder)
    bank = read(folder / "snapshots.json")
    if not 1 <= n <= len(bank):
        raise ValueError("bank too short")
    rows = [read_probe(folder, r, sig) for r in bank[:n] if r["split"] != "test"]
    return dict(
        contract=sig,
        roots=len(rows),
        episodes=len({q["episode"] for q in rows}),
        differences={b + "-" + a: effect(rows, a, b) for a, b in PAIRS},
        means={
            k: {
                key: float(np.mean([r["values"][k][key] for r in rows]))
                for key in rows[0]["values"][k]
            }
            for k in ALL
        },
        calls={
            k: float(np.mean([r["calls"][k] for r in rows])) for k in rows[0]["calls"]
        },
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("branches", "games"))
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, required=True)
    args = ap.parse_args()
    if args.count < 1:
        raise ValueError("positive count")
    result = (games if args.kind == "games" else probes)(args.folder, args.count)
    write_json(args.folder / f"next-{args.kind}-{args.count}.json", result)
    for k, v in result["differences"].items():
        row = v["score"] if args.kind == "games" else v["all"]["score_20"]
        print(k, row.get("delta", row.get("mean")), row["ci"])
