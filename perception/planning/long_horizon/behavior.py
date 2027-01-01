"""Secondary diagnostics for already released evaluation panels.

Match action counts within each seed pair. Separately tabulate observed mass
bands, weighted by decisions or physical ticks. No training or model choice.
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception.data.schemas import digest
from planning.spatial.config import NAMES, StrategyConfig
from planning.spatial.score_balance import SCORES

from .inventory_report import blocks, source, verified_entries
from .panel_audit import CLEAN
from .panels import comparisons
from .public_records import export, table
from .statistics import paired

CUTS = (0, 512, 1024, 1536)
METRICS = (*NAMES, "full_e", "extensions", "merges", "points")
INDEX = {k: i for i, k in enumerate(METRICS)}


def extensions(events, drops):
    """Count a merge once if either parent was created during this drop."""
    created = {}
    consumed = set()
    result = np.zeros((drops, 3), dtype=int)
    levels = Counter()
    last = (0, 0)
    for event in events:
        turn = event["drop"]
        key = event["id"]
        parents = event["parents"]
        rank = 10 if event["clear"] else event["kind"] - 1
        order = (turn, event["tick"])
        if (
            turn not in range(1, drops + 1)
            or key in created
            or order < last
            or rank not in range(11)
            or SCORES[rank] != event["points"]
            or len(parents) > 2
            or len(set(parents)) != len(parents)
            or any(
                p not in created or p in consumed or created[p][1] != rank
                for p in parents
            )
        ):
            raise ValueError("invalid merge history")
        result[turn - 1] += (
            int(any(created[p][0] == turn for p in parents)),
            1,
            event["points"],
        )
        levels[rank] += 1
        created[key] = turn, rank + 1
        consumed.update(parents)
        last = order
    return result, levels


def debug_counts(frames, levels, pre):
    if len(frames) != len(pre):
        raise ValueError("missing first-game geometry")
    possible = Counter()
    matched = Counter()
    clear = Counter()
    for t, (frame, mass) in enumerate(zip(frames, pre, strict=True), 1):
        pieces = [o["kind"] for o in frame["objects"]]
        if (
            frame["stage"] != "before"
            or frame["drop"] != t
            or frame["estimated"]
            or any(k not in range(11) for k in pieces)
            or sum(1 << k for k in pieces) != mass
        ):
            raise ValueError("different pre-drop geometry")
        for k, count in Counter(pieces).items():
            possible[k] += count // 2
        seen = set()
        for edge in frame["pairs"]:
            a, b = edge["i"], edge["j"]
            if (
                not edge["matched"]
                or edge["blockers"] < 0
                or a == b
                or seen.intersection((a, b))
                or min(a, b) < 0
                or max(a, b) >= len(pieces)
                or pieces[a] != pieces[b]
            ):
                raise ValueError("invalid one-to-one matching")
            seen.update((a, b))
            matched[pieces[a]] += 1
            clear[pieces[a]] += int(edge["blockers"] == 0)
    return {
        i: {
            "possible": possible[i],
            "matched": matched[i],
            "unblocked": clear[i],
            "actual": levels[i],
        }
        for i in range(11)
    }


def tick_sum(values, times):
    """Match the episode logger's float32 products and float64 accumulator."""
    return (values.astype(np.float32) * times[:, None].astype(np.float32)).sum(
        axis=0, dtype=np.float64
    )


def measure(row, entry):
    replay = entry["replay"]
    ds = entry["decisions"]
    n = row["drops"]
    if (
        len(ds) != n
        or n == 0
        or not all(q["valid"] and q["action_type"] == "drop" for q in ds)
    ):
        raise ValueError("requires a complete decision ledger")
    outcome, levels = extensions(replay["merges"], n)
    if not np.array_equal(
        outcome.sum(0),
        [int(row[k]) for k in ("same_drop_extensions", "merges", "score")],
    ):
        raise ValueError("changed realized outcomes")
    stock = 0
    pre = []
    elapsed = []
    values = []
    for i, (token, q) in enumerate(zip(replay["tokens"], ds, strict=True)):
        if (
            q["drop_id"] != i + 1
            or token != q["current"]
            or q["merges"] != outcome[i, 1]
            or q["raw_score_delta"] != outcome[i, 2]
            or q["elapsed_ticks"] <= 0
            or q["elapsed_ticks"] != replay["ticks"][i]
            or token not in range(5)
        ):
            raise ValueError("different action interval")
        pre.append(stock)
        stock += (1 << token) - 2048 * q["clears"]
        if stock < 0:
            raise ValueError("invalid stock")
        elapsed.append(q["elapsed_ticks"])
        values.append([q["before_" + k] for k in NAMES])
    x = np.asarray(values)
    times = np.asarray(elapsed)
    if (
        not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
        or times.sum() != row["ticks"]
        or stock + 2048 * row["number_removed"] != row["total_mass"]
    ):
        raise ValueError("bad spatial values")
    for key, means in (
        ("drop_mean_", x.mean(0)),
        ("time_mean_", tick_sum(x, times) / times.sum()),
    ):
        if any(
            not math.isclose(v, float(row[key + k]), rel_tol=1e-10, abs_tol=1e-12)
            for k, v in zip(NAMES, means, strict=True)
        ):
            raise ValueError("different measured features")
    full = x @ np.array(StrategyConfig().weights)
    mat = np.column_stack((x, full, outcome))
    debug = debug_counts(replay["frames"], levels, pre) if not row["episode"] else None
    return {
        "seed": row["seed"],
        "tokens": replay["tokens"],
        "mat": mat,
        "pre": np.array(pre),
        "times": times,
        "debug": debug,
    }


def common(name, a, b):
    for seed in sorted(a):
        for x, y in zip(a[seed], b[seed], strict=True):
            n = min(len(x["tokens"]), len(y["tokens"]))
            if x["seed"] != y["seed"] or not n or x["tokens"][:n] != y["tokens"][:n]:
                raise ValueError("different generated prefix")
            row = {"pair": name, "train_seed": seed, "seed": x["seed"], "turns": n}
            for label, side in (("base", x), ("new", y)):
                values = side["mat"][:n].mean(0)
                row[label + "_last_points"] = int(side["mat"][n - 1, INDEX["points"]])
                row.update({f"{label}_{k}": float(values[i]) for k, i in INDEX.items()})
            yield row


def strata(group):
    debug = {}
    totals = {
        k: {
            "games": 0,
            "decisions": 0,
            "ticks": 0,
            "sum": np.zeros(len(METRICS)),
            "timed": np.zeros(len(NAMES)),
        }
        for k in CUTS
    }
    for s, episodes in group.items():
        debug[s] = episodes[0]["debug"]
        for game in episodes:
            idx = np.searchsorted(CUTS, game["pre"], side="right") - 1
            for i in np.unique(idx):
                chosen = idx == i
                u = totals[CUTS[i]]
                values = game["mat"][chosen]
                times = game["times"][chosen]
                u["games"] += 1
                u["decisions"] += len(values)
                u["ticks"] += int(times.sum())
                u["sum"] += values.sum(0)
                u["timed"] += tick_sum(values[:, : len(NAMES)], times)
    result = {}
    for key, u in totals.items():
        sums = u.pop("sum")
        timed = u.pop("timed")
        result[key] = u | {
            "per_decision": dict(
                zip(METRICS, (sums / u["decisions"]).tolist(), strict=True)
            )
            if u["decisions"]
            else None,
            "by_ticks": dict(zip(NAMES, (timed / u["ticks"]).tolist(), strict=True))
            if u["ticks"]
            else None,
        }
    return {"material": result, "first_game_by_seed": debug}


def check_alignment(by, groups, pairs):
    for name, a, b in comparisons(groups.copy()):
        group = by[name]
        expected = {}
        for s, games in a.items():
            for x, y in zip(games, b[s], strict=True):
                if x["seed"] != y["seed"]:
                    raise ValueError("different game order")
                expected[s, x["seed"]] = min(x["drops"], y["drops"])
        if {k: int(q["turns"]) for k, q in group.items()} != expected:
            raise ValueError("different shared action counts")
        # The score panel stops one action earlier, before the first loss.
        if pairs[name]["common"] is None:
            continue
        delta = math.fsum(
            (float(q["new_points"]) - float(q["base_points"])) * int(q["turns"])
            - int(q["new_last_points"])
            + int(q["base_last_points"])
            for q in group.values()
        ) / len(group)
        if not math.isclose(
            delta, pairs[name]["common"]["common"]["delta"], abs_tol=1e-9
        ):
            raise ValueError("different common score")


def paired_report(rows, pairs, groups):
    by = defaultdict(dict)
    for r in rows:
        key = int(r["train_seed"]), int(r["seed"])
        g = by[r["pair"]]
        if key in g or int(r["turns"]) < 1:
            raise ValueError("invalid matched rows")
        g[key] = r
    if pairs.keys() != by.keys():
        raise ValueError("unexpected comparisons")
    check_alignment(by, groups, pairs)
    result = {}
    for name, group in by.items():
        seeds = sorted({s for s, _ in group})
        env = sorted({e for _, e in group})
        ref = pairs[name]["effects"]["score"]
        if (
            len(group) != len(seeds) * len(env)
            or seeds != sorted(pairs[name]["train_seeds"])
            or len(seeds) != ref["n_train"]
            or len(env) != ref["n_games"]
        ):
            raise ValueError("missing paired observation")
        values = {}
        for k in METRICS:
            x, y = [
                np.array(
                    [[float(group[s, e][label + "_" + k]) for e in env] for s in seeds]
                )
                for label in ("base", "new")
            ]
            r = paired(x, y)
            values[k] = {
                "base": float(x.mean()),
                "new": float(y.mean()),
                **{j: r[j] for j in ["delta", "ci", "per_train_seed"]},
            }
        result[name] = {
            "games": len(group),
            "train": seeds,
            "decisions_per_side": sum(int(q["turns"]) for q in group.values()),
            "values": values,
        }
    return result


def publish(folder, out, label):
    data, groups = source(out, label)
    actors = {m["job"]: m["actor"] for m in data["models"]}
    items = {}
    for arm, s, games in blocks(groups):
        job = games[0]["job"]
        entries = verified_entries(folder / job, games, actors[job])
        items.setdefault(arm, {})[s] = [measure(g, d) for g, d in entries]
    rows = [q for name, x, y in comparisons(items) for q in common(name, x, y)]
    if items.keys() != data["arms"].keys():
        raise ValueError("different policy groups")
    path = out / (label + "-behavior.csv")
    export(path, table(tuple(rows[0]), rows))
    with path.open(encoding="utf8", newline="") as stream:
        stats = paired_report(csv.DictReader(stream), data["pairs"], groups)
    export(
        path.with_suffix(".json"),
        {
            "games_sha256": data["games_sha256"],
            "rows_sha256": digest(path),
            "pairs": stats,
            "arms": {tag: strata(group) for tag, group in items.items()},
            "weights": dict(zip(NAMES, StrategyConfig().weights, strict=True)),
            "scope": "Exploratory. Each game pair has equal weight, using the shared token prefix up to and including the earlier terminal action. Nominal 95% intervals resample training and environment seeds 10000 times. Material bands use lower bounds on mass before each drop, across all games reaching the band. First-game pair counts use only the fully logged episode of each actor. Counts of actual merges cannot identify which proposed pair merged.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=CLEAN)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.folder, args.out, args.label)
