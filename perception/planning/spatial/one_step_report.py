"""Check live-game controls against archived, matched NEXT and single-drop runs."""

import argparse
import math
from pathlib import Path

from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table

from .compare_next import matches, verify_game
from .compare_search import aggregate, matched
from .futures import new_world
from .next_bench import read, setup
from .one_step_games import ARMS, N, obtain, signature
from .search_report import episode_record
from .stage_replay import replay, split_scores
from .stages import summarize

TRIPLES = (("g0_safe", "one0", "next0"), ("g1_safe", "one1", "next1"))


def paired_results(traces, history):
    deltas = {}
    for reference, intermediate, full in TRIPLES:
        for i in range(N):
            matches([traces[a][i]["tokens"] for a in (reference, intermediate, full)])
            if (
                len({traces[a][i]["seed"] for a in (reference, intermediate, full)})
                != 1
            ):
                raise ValueError("unmatched starts")
        a, b, c = reference, intermediate, full
        for left, right in [(a, b), (b, c), (a, c)]:
            p = matched(traces, left, right, N)
            deltas[f"{right}-{left}"] = p
        baseline = deltas[f"{c}-{a}"]
        if baseline != history["comparisons"][f"{c}-{a}"]:
            raise ValueError("reference changed")
        for metric in ("score", "drops", "ticks", "number_removed"):
            if not math.isclose(
                deltas[f"{c}-{b}"][metric]["delta"]
                + deltas[f"{b}-{a}"][metric]["delta"],
                baseline[metric]["delta"],
            ):
                raise ValueError("different matched panels")
    return deltas


def publish(folder, out):
    original = out / "search-games.json"
    prior = read(original)
    sig, old = setup(folder)
    if (
        prior["games"] != N
        or sig != prior["next"]
        or digest(out / "search-games.csv") != prior["rows_sha256"]
    ):
        raise ValueError("wrong archived series")
    env, p = new_world()
    raw = {}
    records = []
    models = {}
    stage = {}
    replayed = {}
    for group in TRIPLES:
        for tag in group:
            data = [
                (obtain if tag in ARMS else verify_game)(folder, tag, i, sig, old)
                for i in range(N)
            ]
            raw[tag] = data
            model = aggregate(data)
            if tag not in ARMS and model["episodes"] != prior["arms"][tag]["episodes"]:
                raise ValueError("different archived traces")
            models[tag] = model
            series = {}
            for info, game in zip(model["episodes"], data, strict=True):
                k = game["seed"]
                if k in series:
                    raise ValueError("duplicate seed")
                series[k] = replay(env, p, game, trace_drops=True)
                # The simulator's stage ledger has no policy identity.
                # Preserve the arm from the signed trace for the join.
                row = episode_record(
                    tag, info, {"arm": game["arm"], **series[k]["row"]}
                )
                records.append(row | {"diverged_from_next": game.get("diverged_at")})
            replayed[tag] = series
            stage[tag] = summarize([u["row"] for u in series.values()])
    deltas = paired_results(raw, prior)
    # Added after inspecting the six decompositions. Keep this separate
    # from the original comparisons in paired_results.
    for x, y in zip(raw["one0"], raw["one1"], strict=True):
        if (x["seed"], x["episode"]) != (y["seed"], y["episode"]):
            raise ValueError("different one-step starts")
        matches([x["tokens"], y["tokens"]])
    deltas["one1-one0"] = matched(raw, "one0", "one1", N)
    split = {}
    for k, d in deltas.items():
        left, right = replayed[d["baseline"]], replayed[d["treatment"]]
        if all(
            r["row"]["gameover"] for series in (left, right) for r in series.values()
        ):
            split[k] = split_scores(left, right)
            if any(
                split[k]["final"][q] != d["score"][q]
                for q in ("delta", "ci", "per_train_seed")
            ):
                raise ValueError("inconsistent matched scores")
        else:
            split[k] = None
        print(k, d["score"]["delta"], d["score"]["ci"], d["drops"]["delta"])
    path = out / "one-step-games.csv"
    export(path, table(tuple(records[0]), records))
    export(
        path.with_suffix(".json"),
        {
            "signature": signature(sig),
            "games": N,
            "original_sha256": digest(original),
            "rows_sha256": digest(path),
            "arms": models,
            "stages": stage,
            "comparisons": deltas,
            "post_hoc": ["one1-one0"],
            "progress": split,
            "scope": "Exploratory on the same eight game seeds. Original references repeated once for pairing. one uses 16 calls and next adds at most 48. Divergence is the first different action, one-based. Common survival is defined retrospectively.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.folder, args.out)
