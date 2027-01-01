"""Public accounting of the matched first-action controls on 840 development roots."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import cluster_mean

from .compare_next import effect
from .futures import STREAMS
from .next_controls import inputs, run
from .next_search import BUDGET, WIDTH

PATHS = [("g" + k + "_safe", "one" + k, "live" + k, "next" + k) for k in "01"]
METRICS = tuple(
    f"{m}_{h}"
    for h in (1, 5, 20)
    for m in ("score", "survived", "high_gain", "clears", "longest_chain")
)


def validate(rows, published):
    if not rows or len(rows) != len({r["index"] for r in rows}):
        raise ValueError("expected distinct board indices")
    methods = {m for path in PATHS for m in path}
    for r, p in zip(rows, published, strict=True):
        if (
            r["index"] != int(p["index"])
            or r["episode"] != int(p["episode"])
            or r["phase"] != p["phase"]
            or any(set(r[name]) != methods for name in ("calls", "values", "actions"))
        ):
            raise ValueError("mismatched board or method")
        recorded = {}
        for ref, one, live, full in PATHS:
            calls = r["calls"]
            if not (
                calls[ref] == BUDGET
                and calls[one] == WIDTH
                and WIDTH <= calls[live] == calls[full] <= BUDGET
            ):
                raise ValueError("budget mismatch")
            values = r["values"]
            for k in (ref, full):
                if (
                    r["actions"][k] != int(p[k + "_action"])
                    or calls[k] != int(p[k + "_calls"])
                    or any(float(p[k + "_" + m]) != values[k][m] for m in METRICS)
                ):
                    raise ValueError("published comparison changed")
            for k in (ref, one, live, full):
                a = r["actions"][k]
                if (
                    a not in range(512)
                    or set(values[k]) != set(METRICS)
                    or recorded.setdefault(a, values[k]) != values[k]
                ):
                    raise ValueError("same action produced different outcomes")
            c = r["choices"]
            if (
                c[one]["live_replies"]
                and r["actions"][one] != r["actions"][live]
                or bool(c[live]["live_replies"]) != bool(c[full]["live_replies"])
                or not c[live]["live_replies"]
                and r["actions"][one] != r["actions"][live]
                or len({values[k]["survived_1"] for k in (one, live, full)}) != 1
            ):
                raise ValueError("feasibility choice changed")


def contrasts(rows):
    pairs = {}
    for ref, one, live, full in PATHS:
        chain = (ref, one, live, full)
        for a, b in [*zip(chain, chain[1:]), (one, full), (ref, full)]:
            pairs[b + "-" + a] = effect(rows, a, b)
        stages = [pairs[b + "-" + a] for a, b in zip(chain, chain[1:])]
        for key in METRICS:
            if not math.isclose(
                sum(s["all"][key]["mean"] for s in stages),
                pairs[full + "-" + ref]["all"][key]["mean"],
                abs_tol=1e-10,
            ):
                raise ValueError("difference does not sum")
    return pairs


def tie_summary(rows):
    """Post hoc partition of the live-to-next gain, retaining the full denominator."""
    groups = [r["episode"] for r in rows]
    result = {}
    for _, _, a, b in PATHS:
        parts = {}
        for key in ("same", "lower", "higher"):
            changes = []
            for r in rows:
                delta = r["values"][b]["score_1"] - r["values"][a]["score_1"]
                kind = "same" if delta == 0 else "lower" if delta < 0 else "higher"
                changed = r["actions"][a] != r["actions"][b] and kind == key
                if changed and not all(
                    r["choices"][name]["live_replies"] for name in (a, b)
                ):
                    raise ValueError(
                        "this partition assumes feasible replies on every change"
                    )
                changes.append(changed)
            parts[key] = dict(
                changed=sum(changes),
                **{
                    m: cluster_mean(
                        groups,
                        [
                            r["values"][b][m] - r["values"][a][m] if changed else 0.0
                            for r, changed in zip(rows, changes, strict=True)
                        ],
                    )
                    for m in ("score_1", "score_5", "score_20", "survived_20")
                },
            )
        result[b + "-" + a] = parts
    return result


def public_rows(rows):
    for r in rows:
        for ref, one, live, full in PATHS:
            for m in (ref, one, live, full):
                choice = r["choices"].get(m, {})
                yield dict(
                    index=r["index"],
                    episode=r["episode"],
                    phase=r["phase"],
                    method=m,
                    action=r["actions"][m],
                    calls=r["calls"][m],
                    checked_replies=choice.get("replies"),
                    surviving_replies=choice.get("live_replies"),
                    **{k: r["values"][m][k] for k in METRICS},
                )


def publish(folder, out):
    tasks = inputs(folder, 1000)
    rows = [run(q) for q in tasks]
    history = out / "next-development.csv"
    with history.open(encoding="utf8", newline="") as src:
        validate(rows, list(csv.DictReader(src)))
    if len(rows) != 840 or len({r["episode"] for r in rows}) != 210:
        raise ValueError("incomplete development bank")
    pairs = contrasts(rows)
    methods = {
        m: {k: float(np.mean([r["values"][m][k] for r in rows])) for k in METRICS}
        | dict(calls=float(np.mean([r["calls"][m] for r in rows])))
        for chain in PATHS
        for m in chain
    }
    table_rows = list(public_rows(rows))
    dest = out / "next-controls.csv"
    export(dest, table(tuple(table_rows[0]), table_rows))
    export(
        dest.with_suffix(".json"),
        dict(
            roots=len(rows),
            episodes=210,
            streams=STREAMS,
            additional_actions=sum(r["new"] for r in rows),
            methods=methods,
            pairs=pairs,
            tie_breakdown=tie_summary(rows),
            reference_sha256=digest(history),
            rows_sha256=digest(dest),
            signature=tasks[0][3],
            scope="Post hoc, development only. One executed action followed by the frozen PPO. Root-level average with source-game bootstrap. one uses no replies to decide. Reply counts for one are diagnostic, read afterward from the same original beam. Adjacent stage differences add exactly in means only.",
        ),
    )
    for key, x in pairs.items():
        print(key, x["disagree"], x["all"]["score_20"], x["all"]["survived_20"]["mean"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    publish(args.folder, args.out)
