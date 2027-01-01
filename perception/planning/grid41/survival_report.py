"""Publish paired survival, scores and stage counts for independently replayed games."""

from collections import defaultdict

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired

from .collect import path_for, unpack
from .design import HOLD, PUBLIC, read
from .release_fit import rows
from .survival import (
    ARMS,
    CAP,
    PLAN,
    N,
    arguments,
    assignment,
    execute,
    history,
    record_path,
    schedule,
)

PAIRS = (
    ("life16", "base2"),
    ("life16", "life2"),
    ("life16", "gain16"),
    ("life2", "base2"),
    ("gain16", "base2"),
)
METRICS = (
    "drops",
    "score",
    "after1024",
    "after1536",
    "after2048",
    "ticks",
    "watermelon",
    "W_live",
    "W_held",
    "WM_live",
    "WM_held",
    "WW_live",
    "clears",
)
TOTAL = (
    "births",
    "clears",
    "watermelon",
    "W_live",
    "W_held",
    "WM_live",
    "WM_held",
    "WW_live",
    "missed",
    "wrong",
    "changed",
    "different",
    "censored",
    "drops",
    "after1024",
    "after1536",
    "after2048",
    "calls",
    "late_calls",
)


def validate(records):
    seeds = schedule()
    if len(records) != N * len(ARMS):
        raise ValueError("require all matched games")
    blocks = defaultdict(list)
    parity = {}
    common = {}
    seen = {}
    for r in records:
        i = int(r["index"])
        s = int(r["seed"])
        k = r["arm"]
        n = int(r["drops"])
        t = int(r["opening"])
        late = n - t
        if (
            i not in range(N)
            or seeds[i] != s
            or k not in ARMS
            or len(blocks[k]) != i
            or not 0 < t <= n
            or not 0
            <= int(r["after2048"])
            <= int(r["after1536"])
            <= int(r["after1024"])
            == late
            or any(int(r[key]) < 0 for key in set(METRICS + TOTAL))
            or int(r["watermelon"]) != int(int(r["births"]) > 0)
            or not 0 <= int(r["WM_held"]) <= int(r["WM_live"]) <= int(r["W_live"]) <= 1
            or int(r["W_live"]) != int(late > 0)
            or not int(r["WM_held"])
            <= int(r["W_held"])
            <= min(int(r["W_live"]), int(r["watermelon"]))
            or int(r["WW_live"]) > int(r["WM_live"])
            or not int(r["censored"]) in (0, 1)
            or not int(r["missed"]) <= min(1 - int(r["censored"]), int(r["wrong"]))
            or not 41 * late
            <= int(r["late_calls"])
            <= (CAP if k.endswith("16") else 71) * late
            or not 41 * t <= int(r["calls"]) - int(r["late_calls"]) <= 71 * t
            or max(int(r["changed"]), int(r["different"]))
            > (late if k.endswith("16") else 0)
            or not 0 <= float(r["seconds"]) < 1e6
            or (float(r["seconds"]) > 0) != (k == "base2" or late > 0)
        ):
            raise ValueError("invalid survival arm")
        gate = (r["gate"], t, int(r["calls"]) - int(r["late_calls"]))
        if common.setdefault(i, gate) != gate:
            raise ValueError("unmatched material gate")
        key = (s, r["action_hash"])
        result = (r["final"], *(int(r[m]) for m in METRICS))
        if seen.setdefault(key, result) != result:
            raise ValueError("same action tape, different outcomes")
        if k in ("life16", "gain16") and parity.setdefault(key, int(r["calls"])) != int(
            r["calls"]
        ):
            raise ValueError("inconsistent long search cost")
        blocks[k].append(r)
    if set(blocks) != set(ARMS) or any(len(v) != N for v in blocks.values()):
        raise ValueError("incomplete panel")
    return blocks


def series(group, key):
    return np.array([[int(r[key]) for r in group]], float)


def summarize(group):
    sums = {k: sum(int(r[k]) for r in group) for k in TOTAL}
    scores = series(group, "score")[0]
    n = sums["after1024"]
    q = np.quantile(scores, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {
        "games": len(group),
        "total": sums,
        "mean_score": float(scores.mean()),
        "quantiles": dict(
            zip(("p10", "p25", "median", "p75", "p90"), map(float, q), strict=True)
        ),
        "mean_drops": sums["drops"] / len(group),
        "mean_after1024": n / len(group),
        "late_calls_per_drop": sums["late_calls"] / n if n else None,
        "calls_per_drop": sums["calls"] / sums["drops"],
        "measured_seconds": sum(float(r["seconds"]) for r in group),
        "peak": int(scores.max()),
        "peak_index": int(scores.argmax()),
    }


def analysis(records):
    groups = validate(records)
    arms = {k: summarize(groups[k]) for k in ARMS}
    differences = {}
    for x, y in PAIRS:
        effect = {
            m: paired(series(groups[y], m), series(groups[x], m)) for m in METRICS
        }
        # Relative effects have different denominators. Absolute paired
        # increments and both resampling intervals must be identical.
        if any(
            effect["drops"][k] != effect["after1024"][k]
            for k in ("delta", "ci", "wins", "ties")
        ):
            raise ValueError("different prefix lengths")
        differences[x + "-" + y] = effect
    q = differences["life16-base2"]["drops"]
    complete = all(not v["total"]["censored"] for v in arms.values())
    return {
        "arms": arms,
        "effects": differences,
        "primary": "life16-base2",
        "no_censoring": complete,
        "survival_rule": bool(complete and q["delta"] >= 5 and q["ci"][0] > 0),
    }


def peak(folder, tag, block, i, pin, sig):
    seed = schedule()[i]
    f = path_for(folder, "opening", i, 2)
    g = base = unpack(f, pin)
    if tag != "base2":
        stamp = digest_obj([sig, i, seed, digest(f)])
        g = unpack(record_path(folder, i, tag), stamp)
    r, tokens, actions, _ = history(g, base, seed, tag)
    if ({"index": i} | r) != block[i] or r["censored"]:
        raise ValueError("different selected tape")
    game = {
        k: r[k]
        for k in (
            "seed",
            "score",
            "drops",
            "ticks",
            "clears",
            "censored",
            "final",
            "opening",
        )
    }
    game.update(hold=HOLD, tokens=tokens, actions=actions)
    return {
        "format": "classic-life41-v1",
        "id": tag,
        "panel_index": i,
        "selection": "highest score in arm, earliest matching seed index on ties",
        "assignment": sig,
        "game": game,
        "hash": digest_obj(game),
    }


def publish(base, life, folder, n):
    pin, sig = assignment(base, life)
    held, records = execute(base, life, folder, n, verify=True)
    if held != sig:
        raise ValueError("changed panel signature")
    report = analysis(records)
    dst = PUBLIC / "survival41.csv"
    export(dst, table(tuple(records[0]), records))
    if analysis(rows(dst)) != report:
        raise ValueError("survival summary did not round trip")
    groups = validate(records)
    if report["no_censoring"]:
        for tag in ARMS:
            i = report["arms"][tag]["peak_index"]
            export(
                PUBLIC / f"survival41-peak-{tag}.json",
                peak(folder, tag, groups[tag], i, pin, sig),
            )
    export(
        PUBLIC / "survival41.json",
        report
        | {
            "assignment": sig,
            "base": pin,
            "life": digest(life),
            "rows_sha256": digest(dst),
            "plan": read(PLAN),
            "measured_seconds": "C++ decision time only. base2 includes the common opening. Other arms time the continuation only. Calls include the opening in every arm.",
        },
    )
    print(report["effects"]["life16-base2"]["drops"])


if __name__ == "__main__":
    args = arguments(__doc__)
    publish(
        args.base.resolve(strict=True),
        args.life.resolve(strict=True),
        args.folder,
        args.workers,
    )
