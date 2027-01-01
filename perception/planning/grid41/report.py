"""Paired whole-game grid evaluation. Reconstruct every trace before release."""

import argparse
import platform
import time
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired
from planning.parallel import bounded, workers

from .collect import path_for, replay, unpack
from .design import CAP, DATA, PUBLIC, allocation, identity, plan, read
from .evaluate import MODES, episode, load_record, lock, validate_frozen
from .release_fit import rows

OUTCOMES = (
    "score",
    "drops",
    "ticks",
    "watermelon",
    "clears",
    "live_mass",
    "W_live",
    "W_held",
    "WM_live",
    "WM_held",
    "WW_live",
)
PAIRS = (
    ("native28", "distill4"),
    ("distill2", "distill4"),
    ("native28", "distill2"),
    ("prior512", "mask41"),
    ("prior512", "native16"),
    ("mask41", "native16"),
    ("native16", "native28"),
    ("teacher2", "teacher4"),
)
TEACHERS = ("teacher2", "teacher4")
ORDERS = tuple(MODES) + TEACHERS


def trace_row(i, tag, parent, game, latency_s, aux):
    width, hold = MODES.get(tag, (41, 28))
    actions, tokens = game["actions"], game["tokens"]
    return {
        "index": i,
        "tag": tag,
        "parent": parent,
        "bins": width,
        "hold": hold,
        **{k: v for k, v in game.items() if k not in ("actions", "tokens")},
        "watermelon": int(game["births"] > 0),
        "action_hash": digest_obj(actions),
        "token_hash": digest_obj(tokens),
        "mean_ms": 1000 * latency_s / len(actions),
        **aux,
    }


def environment(args):
    folder, i, seed, signature, teacher = args
    records = []
    histories = []
    for q in plan()["init"]:
        parent = q["s"]
        for tag in MODES:
            rec = load_record(folder, parent, i, tag, seed, signature)
            original = rec["game"]
            g, _ = episode(tag, seed, actions=original["actions"])
            if g != original:
                raise ValueError("different policy replay")
            elapsed_ns = np.asarray(rec["ns"])
            aux = {
                "calls": 0,
                "wrong_reward": 0,
                "wrong_end": 0,
                "changed": 0,
                "p95_ms": float(np.quantile(elapsed_ns, 0.95) / 1e6),
            }
            records.append(trace_row(i, tag, parent, g, elapsed_ns.sum() / 1e9, aux))
            histories.append(g["tokens"])
    for depth in (2, 4):
        source = unpack(path_for(folder, "test", i, depth), teacher)
        reference = replay(source, seed, depth)
        g, _ = episode("native28", seed, actions=reference["actions"])
        if (
            any(
                g[k] != reference[k]
                for k in (
                    "score",
                    "drops",
                    "ticks",
                    "tokens",
                    "final",
                    "clears",
                    "censored",
                )
            )
            or g["births"] != reference["watermelons"]
        ):
            raise ValueError("different teacher replay")
        aux = {k: reference[k] for k in ("wrong_reward", "wrong_end", "changed")}
        aux.update({"calls": sum(reference["calls"]), "p95_ms": None})
        records.append(
            trace_row(i, "teacher" + str(depth), 0, g, reference["seconds"], aux)
        )
        histories.append(g["tokens"])
    longest = max(histories, key=len)
    for h in histories:
        if h != longest[: len(h)]:
            raise ValueError("different token order across arms")
    proof = digest_obj(longest[: min(map(len, histories))])
    for r in records:
        r["prefix"] = proof
    return i, records


def validate(records):
    parents = [p["s"] for p in plan()["init"]]
    seeds = allocation()["test"]
    expected = {
        (s, k, p)
        for s in seeds
        for k in ORDERS
        for p in ([0] if k in TEACHERS else parents)
    }
    blocks = {}
    seen = {}
    common = {}
    start = {}
    for row in records:
        s, tag, parent = int(row["seed"]), row["tag"], int(row["parent"])
        key = (s, tag, parent)
        width, hold = MODES.get(tag, (41, 28))
        n = int(row["drops"])
        calls = int(row["calls"])
        if (
            key not in expected
            or key in blocks
            or not 0 <= int(row["index"]) < len(seeds)
            or s != seeds[int(row["index"])]
            or n <= 0
            or int(row["bins"]) != width
            or int(row["hold"]) != hold
            or not 0 < float(row["mean_ms"]) < 1e7
            or any(int(row[k]) < 0 for k in OUTCOMES)
            or int(row["censored"]) not in (0, 1)
            or int(row["watermelon"]) != int(int(row["births"]) > 0)
            or not 0
            <= int(row["WM_held"])
            <= int(row["W_held"])
            <= int(row["watermelon"])
            <= 1
            or not 0
            <= int(row["WW_live"])
            <= int(row["WM_live"])
            <= int(row["W_live"])
            <= 1
            or int(row["WM_held"]) > int(row["WM_live"])
            or int(row["W_held"]) > int(row["W_live"])
            or any(
                int(row[k]) not in range(n + 1)
                for k in ("wrong_reward", "wrong_end", "changed")
            )
        ):
            raise ValueError("bad game or resolution")
        if tag in TEACHERS:
            if not 41 * n <= calls <= CAP[int(tag[-1])] * n or row["p95_ms"] not in (
                "",
                None,
            ):
                raise ValueError("bad teacher budget")
        elif calls or not 0 < float(row["p95_ms"]) < 1e7:
            raise ValueError("student must be search-free")
        if (
            common.setdefault(s, row["prefix"]) != row["prefix"]
            or start.setdefault((s, width), row["initial"]) != row["initial"]
        ):
            raise ValueError("different common seed")
        activity = (s, width, hold, row["action_hash"])
        result = (row["final"], row["token_hash"], *(int(row[k]) for k in OUTCOMES))
        if seen.setdefault(activity, result) != result:
            raise ValueError("same trace different game")
        blocks[key] = row
    if blocks.keys() != expected:
        raise ValueError("incomplete test")
    return {
        tag: [
            [blocks[s, tag, p] for s in seeds]
            for p in ([0] if tag in TEACHERS else parents)
        ]
        for tag in ORDERS
    }


def series(group, metric):
    return np.asarray([[int(q[metric]) for q in block] for block in group], float)


def arm(group):
    allrows = [r for a in group for r in a]
    mat = series(group, "score")
    n = sum(int(r["drops"]) for r in allrows)

    def total(k):
        return sum(int(r[k]) for r in allrows)

    p10, median, p90 = np.quantile(mat, [0.1, 0.5, 0.9])
    q = max(allrows, key=lambda r: int(r["score"]))
    return {
        "n": len(allrows),
        "parents": len(group),
        "mean": float(mat.mean()),
        "median": float(median),
        "p10": float(p10),
        "p90": float(p90),
        "parent_means": mat.mean(1).tolist(),
        "mean_drops": n / len(allrows),
        "total_drops": n,
        "peak": int(q["score"]),
        "peak_parent": int(q["parent"]),
        "peak_index": int(q["index"]),
        "mean_ms": sum(float(r["mean_ms"]) * int(r["drops"]) for r in allrows) / n,
        "calls_per_drop": total("calls") / n,
        "score_per_drop": total("score") / n,
        **{
            k: total(k)
            for k in (
                "censored",
                "watermelon",
                "births",
                "clears",
                "W_live",
                "W_held",
                "WM_live",
                "WM_held",
                "WW_live",
                "calls",
                "wrong_reward",
                "wrong_end",
                "changed",
            )
        },
    }


def summarize(records):
    groups = validate(records)
    arms = {k: arm(g) for k, g in groups.items()}
    contrasts = {}
    for x, y in PAIRS:
        dif = {k: paired(series(groups[x], k), series(groups[y], k)) for k in OUTCOMES}
        original = arms[x]["mean"]
        q = dif["score"]
        complete = not (arms[x]["censored"] + arms[y]["censored"])
        contrasts[y + "-" + x] = {
            "metrics": dif,
            "no_censoring": complete,
            "score_rule": complete and q["ci"][0] > 0 and q["delta"] >= 0.05 * original,
            "within_margin": complete and q["ci"][0] > -0.05 * original
            if x == "prior512"
            else None,
        }
    return {
        "arms": arms,
        "contrasts": contrasts,
        "primary": "distill4-native28",
        "score_rule": contrasts["distill4-native28"]["score_rule"],
    }


def publish(folder, exe, out, n):
    sig = lock(folder, exe)
    pin = validate_frozen(folder, exe)
    if read(out / "grid41-models.json")["selection"] != pin:
        raise ValueError("different model lock")
    teacher = identity(exe)
    tasks = [
        (folder, i, seed, sig, teacher) for i, seed in enumerate(allocation()["test"])
    ]
    t = time.monotonic()
    data = {}
    with workers(n, force=True) as pool:
        for i, block in bounded(pool, environment, tasks, n):
            data[i] = block
            if len(data) % 8 == 0:
                print(
                    "checked",
                    len(data),
                    len(tasks),
                    round(time.monotonic() - t),
                    flush=True,
                )
    records = [q for i in range(len(tasks)) for q in data[i]]
    report = summarize(records)
    csv = out / "grid41-test.csv"
    export(csv, table(tuple(records[0]), records))
    if report != summarize(rows(csv)):
        raise ValueError("different published comparisons")
    export(
        out / "grid41-test.json",
        report
        | {
            "assignment": sig,
            "students": pin,
            "teacher": teacher,
            "rows_sha256": digest(csv),
            "host": {"system": platform.system(), "architecture": platform.machine()},
            "scope": "128 matched starts. Crossed training and environment seed intervals (10000 resamples), environment only for teachers. Each student action is one neural forward pass. Mean inference time excludes engine steps. C++ search times exclude real execution. Comparisons other than the declared primary are exploratory.",
        },
    )
    print(
        "primary",
        report["contrasts"][report["primary"]]["metrics"]["score"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--folder", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=PUBLIC)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    publish(args.folder, args.executable, args.out, args.workers)
