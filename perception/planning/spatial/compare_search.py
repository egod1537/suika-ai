"""Validate public-token prefixes and compare whole games under a fixed search budget."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import describe, paired_games, survival
from planning.state import seed_for

ARMS = ("random", "ppo", "g0", "g1", "m0", "m1")


def read(path):
    return json.loads(path.read_bytes())


def outcome(row):
    return dict(
        seed=row["seed"],
        score=row["score"],
        drops=row["drops"],
        ticks=row["ticks"],
        number_removed=row["clears"],
        watermelon=row["top"],
        illegal=0,
        termination_reason="gameover" if row["terminal"] else "drop_limit",
        latency_ms=[1000 * a["elapsed_s"] for a in row["stats"]],
    )


def check(folder, arm, i, spec, sig):
    path = folder / "search-games" / f"{arm}-{i:03}.json"
    row = read(path)
    budget = {"g": spec["g_width"], "m": spec["m_sims"]}.get(arm[0], 0)
    n = row["drops"]
    if (
        row["contract"] != sig
        or arm != row["arm"]
        or row["episode"] != i
        or row["seed"] != seed_for("spatial-search-game-v1", i)
        or len(row["tokens"]) != n
        or len(row["actions"]) != n
        or len(row["stats"]) != n
        or not 0 < n <= 200000
        or any(not 0 <= a < 512 for a in row["actions"])
        or any(a["simulations"] != budget for a in row["stats"])
        or not (row["terminal"] or row["censored"] or n == 200000)
        or row["terminal"]
        and row["censored"]
    ):
        raise ValueError(f"unmatched budget or incomplete game {path}")
    row["sha256"] = digest(path)
    return row


def aggregate(rows):
    values = [outcome(row) for row in rows]
    stats = [q for r in rows for q in r["stats"]]

    def total(k):
        return sum(x.get(k, 0) for x in stats)

    return dict(
        summary=describe(values),
        survival=survival(values),
        simulation_totals={
            k: total(k)
            for k in (
                "simulations",
                "calls",
                "nodes",
                "clones",
                "ticks",
                "restore_s",
                "physics_s",
                "eval_s",
                "elapsed_s",
            )
        },
        simulation_calls_per_drop=total("calls") / len(stats),
        ticks_per_drop=total("ticks") / len(stats),
        max_rss_bytes=max(r["rss"] for r in rows),
        wall_s=sum(r["elapsed"] for r in rows),
        episodes=[
            {
                k: r[k]
                for k in (
                    "episode",
                    "seed",
                    "score",
                    "ticks",
                    "drops",
                    "clears",
                    "top",
                    "elapsed",
                    "sha256",
                    "censored",
                    "terminal",
                )
            }
            for r in rows
        ],
    )


def matched(rows, a, b, n):
    x, y = rows[a][:n], rows[b][:n]

    def effect(metric):
        result = paired_games(
            {0: list(map(outcome, x))}, {0: list(map(outcome, y))}, metric=metric
        )
        if n == 1:
            result.update(ci=None, env_only_ci=None, draws=0)
        return result

    return dict(
        baseline=a,
        treatment=b,
        count=n,
        **{key: effect(key) for key in ("score", "drops", "ticks", "number_removed")},
        by_episode=[
            dict(
                episode=r["episode"],
                seed=r["seed"],
                delta=s["score"] - r["score"],
                prefix=min(r["drops"], s["drops"]),
            )
            for r, s in zip(x, y, strict=True)
        ],
    )


def evaluate(folder, games, mcts):
    if not 1 <= mcts <= games:
        raise ValueError("invalid matched cohort")
    manifest = read(folder / "search-games/manifest.json")
    spec, sig = manifest["spec"], manifest["signature"]
    if (
        sig != digest_obj(spec)
        or spec["source"] != digest(folder / "snapshots.json")
        or spec["actor"] != digest(folder / "inputs/legacy.pt")
    ):
        raise ValueError("source or search implementation mismatch")
    rows = defaultdict(list)
    for i in range(games):
        for arm in ARMS if i < mcts else ARMS[:4]:
            r = check(folder, arm, i, spec, sig)
            for other, entries in rows.items():
                if len(entries) <= i:
                    continue
                q = entries[i]
                n = min(q["drops"], r["drops"])
                if q["tokens"][:n] != r["tokens"][:n]:
                    raise ValueError(f"different public streams {i}: {arm}, {other}")
            rows[arm].append(r)
    comparisons = [
        ("random", "ppo", games),
        ("ppo", "g0", games),
        ("ppo", "g1", games),
        ("g0", "g1", games),
        ("m0", "m1", mcts),
        ("g0", "m0", mcts),
        ("g1", "m1", mcts),
        ("ppo", "m1", mcts),
    ]
    report = dict(
        signature=sig,
        settings=spec,
        games=games,
        mcts_games=mcts,
        draws=10000,
        common_streams_verified=True,
        arms={k: aggregate(v) for k, v in rows.items()},
        differences={
            f"{b}_minus_{a}": matched(rows, a, b, n) for a, b, n in comparisons
        },
    )
    write_json(folder / f"search-report-{games}-{mcts}.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--mcts", type=int, default=4)
    args = parser.parse_args()
    result = evaluate(args.folder, args.games, args.mcts)
    for arm, entry in result["arms"].items():
        s = entry["summary"]
        print(arm, s["n"], s["mean"], s["mean_drops"], s["clears"], s["latency_ms"])
    for pair, summary in result["differences"].items():
        print(pair, summary["score"]["delta"], summary["score"]["ci"])
