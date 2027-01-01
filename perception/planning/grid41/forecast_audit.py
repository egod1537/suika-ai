"""Audit missed final losses and the first disagreement on fixed test tapes."""

import argparse
from collections import defaultdict
from pathlib import Path

from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table

from .collect import path_for, unpack
from .design import DATA, PUBLIC, allocation, identity, read

CUTS = (0, 512, 1024, 1536, 2048)
MEASURES = (
    "drops",
    "changes",
    "missed",
    "caught",
    "warned_live",
    "safe_live",
    "wrong_gain",
)


def common(a, b):
    """The first two levels must agree on every still-shared decision."""
    for t, (x, y) in enumerate(zip(a, b), 1):
        if (
            any(x[k] != y[k] for k in ("before", "current", "next", "one", "two"))
            or [v[:3] for v in x["deep"]] != [v[:3] for v in y["deep"]]
            or x["a"] != y["two"]
        ):
            raise ValueError("different initial search")
        if x["a"] != y["a"]:
            return t
        if x["tick"] != y["tick"] or x["score"] != y["score"]:
            raise ValueError("inconsistent action")
    if len(a) != len(b):
        raise ValueError("length mismatch")
    return 0


def intervals(g):
    """Use the cumulative mass of all previous drops, without resetting after a clear."""
    total = score = 0
    buckets = {k: dict.fromkeys(MEASURES, 0) for k in CUTS}
    trace = g["turns"]
    for turn, r in enumerate(trace, 1):
        q = buckets[max(k for k in CUTS if k <= total)]
        lost = turn == len(trace) and g["end"] == "danger_line"
        warned = r["predicted_end"]
        q["drops"] += 1
        q["changes"] += int(r["a"] != r["two"])
        status = (
            ("caught" if warned else "missed")
            if lost
            else ("warned_live" if warned else "safe_live")
        )
        q[status] += 1
        q["wrong_gain"] += int(r["predicted_points"] != r["score"] - score)
        score = r["score"]
        total += 1 << r["current"]
    return {k: v for k, v in buckets.items() if v["drops"]}


def aggregate(records):
    seeds = allocation()["test"]
    by = defaultdict(list)
    totals = {
        str(depth): {str(k): dict.fromkeys(MEASURES, 0) for k in CUTS}
        for depth in (2, 4)
    }
    seen = set()
    for r in records:
        i, s, d, k = [int(r[j]) for j in ("index", "seed", "depth", "mass_from")]
        if (
            i not in range(len(seeds))
            or s != seeds[i]
            or d not in (2, 4)
            or k not in CUTS
            or (i, d, k) in seen
        ):
            raise ValueError("invalid interval assignment")
        seen.add((i, d, k))
        q = {m: int(r[m]) for m in MEASURES}
        if (
            q["drops"] <= 0
            or min(q.values()) < 0
            or max(q.values()) > q["drops"]
            or sum(q[t] for t in ("caught", "missed", "warned_live", "safe_live"))
            != q["drops"]
            or d == 2
            and q["changes"]
        ):
            raise ValueError("invalid forecast counts")
        for m, v in q.items():
            totals[str(d)][str(k)][m] += v
        by[i, d].append(r)
    first = []
    for i in range(len(seeds)):
        for d in (2, 4):
            g = by[i, d]
            if not g or int(g[0]["mass_from"]) != 0:
                raise ValueError("missing paired history")
            if sum(int(r["missed"]) + int(r["caught"]) for r in g) != 1 - int(
                g[0]["censored"]
            ) or any(int(r["difference"]) != int(by[i, 2][0]["difference"]) for r in g):
                raise ValueError("invalid terminal counts or divergence")
        t = int(by[i, 2][0]["difference"])
        if not 0 <= t <= min(sum(int(r["drops"]) for r in by[i, d]) for d in (2, 4)):
            raise ValueError("impossible first difference")
        if bool(t) != any(int(r["changes"]) for r in by[i, 4]):
            raise ValueError("missing choice change")
        if t:
            first.append(t)
    return {"seeds": len(seeds), "first_difference": first, "intervals": totals}


def audit(folder, exe, out):
    test = read(out / "grid41-test.json")
    sig = identity(exe)
    if test["teacher"] != sig:
        raise ValueError("different teacher")
    records = []
    for i, seed in enumerate(allocation()["test"]):
        tapes = [unpack(path_for(folder, "test", i, d), sig) for d in (2, 4)]
        difference = common(*[g["turns"] for g in tapes])
        for d, game in zip((2, 4), tapes, strict=True):
            if game["seed"] != seed or game["depth"] != d:
                raise ValueError("different assignment")
            for k, q in intervals(game).items():
                records.append(
                    {
                        "index": i,
                        "seed": seed,
                        "depth": d,
                        "difference": difference,
                        "censored": int(game["end"] == "max_turns"),
                        "mass_from": k,
                        **q,
                    }
                )
    result = aggregate(records)
    for d, groups in result["intervals"].items():
        arm = test["arms"]["teacher" + d]
        for a, b in (
            ("total_drops", "drops"),
            ("wrong_reward", "wrong_gain"),
            ("changed", "changes"),
        ):
            if arm[a] != sum(t[b] for t in groups.values()):
                raise ValueError("unmatched totals")
        if arm["wrong_end"] != sum(
            t["warned_live"] + t["missed"] for t in groups.values()
        ):
            raise ValueError("unmatched forecast errors")
    dest = out / "grid41-forecast.csv"
    export(dest, table(tuple(records[0]), records))
    export(
        dest.with_suffix(".json"),
        result
        | {
            "rows_sha256": digest(dest),
            "assignment": test["assignment"],
            "scope": "Retrospective. Buckets use cumulative input mass before dropping. Censored endpoints are not losses. The two evaluations share all roots through the first different action. Later differences count local choices on the respective trajectories.",
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable", type=Path)
    ap.add_argument("--out", type=Path, default=PUBLIC)
    ap.add_argument("--folder", type=Path, default=DATA)
    args = ap.parse_args()
    audit(args.folder, args.executable, args.out)
