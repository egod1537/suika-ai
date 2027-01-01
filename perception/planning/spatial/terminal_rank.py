"""Measure missed deaths separately from accuracy on the recorded policy.

The leaf table stores predictions. Truth for the selected move comes from the
finished game. Positive alternative labels come only from replayed pairs.
Section 20 of the shared study note motivated this retrospective audit.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from perception.data.schemas import digest, write_json

from .stage_replay import csv_rows, read
from .terminal_audit import read_records
from .terminal_pairs import REPLIES


def confusion(turns, deaths, errors, missed):
    false_death = errors - missed
    tn = turns - deaths - false_death
    tp = deaths - missed
    if min(turns, deaths, errors, missed, false_death, tn, tp) < 0 or deaths == 0:
        raise ValueError("inconsistent outcome counts")
    return dict(
        decisions=turns,
        actual_deaths=deaths,
        correct_deaths=tp,
        missed_deaths=missed,
        correct_live=tn,
        false_deaths=false_death,
        accuracy=(tn + tp) / turns,
        missed_fraction=missed / deaths,
        death_given_predicted_live=missed / (missed + tn) if missed + tn else None,
        death_recall=tp / deaths,
        death_precision=tp / (tp + false_death) if tp + false_death else None,
    )


def options(path):
    leaves = defaultdict(dict)
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            seed, a, b, alive, gain = map(
                int,
                (
                    row[k]
                    for k in (
                        "seed",
                        "first_bin",
                        "second_bin",
                        "next_live",
                        "cumulative_points",
                    )
                ),
            )
            value = float(row["next_value"])
            group = leaves[seed, a]
            if (
                not 0 <= a < 64
                or not 0 <= b < 64
                or b in group
                or alive not in (0, 1)
                or not math.isfinite(value)
                or gain < 0
                or bool(alive) != (value > -1e5)
            ):
                raise ValueError("invalid NEXT prediction")
            group[b] = (alive, value, gain)
    return leaves


def rank(q, leaves):
    if (
        not q["expanded"]
        or not q["predicted_live"]
        or not set(REPLIES[:7]) <= leaves.keys()
        or any(x[2] < q["predicted_points"] for x in leaves.values())
    ):
        raise ValueError("unavailable expanded node or reply")
    best = max(leaves, key=lambda b: (leaves[b][1], -b))
    live = sum(v[0] for v in leaves.values())
    return dict(
        first=q["trial_action"],
        first_value=q["predicted_value"],
        first_live=bool(q["live_28"]),
        actual_first_gain=q["points_28"],
        leaf=best,
        leaves=len(leaves),
        live=live,
        fraction=live / len(leaves),
        value=0.15 * q["predicted_value"] + 0.85 * leaves[best][1],
    )


def decision(nodes, actual):
    ranked = sorted(nodes.values(), key=lambda x: (-x["first_value"], x["first"]))
    win = max(ranked, key=lambda x: x["value"])
    alt = max(ranked, key=lambda x: (x["fraction"], x["value"]))
    if win["first"] != actual or win["first_live"]:
        raise ValueError("prediction does not reproduce the observed loss")
    return win, alt


def assess(folder, archive):
    source = folder / "terminal-pairs.json"
    records = read(source)
    if records["summary"]["replayed"] != records["summary"]["witnesses"] or any(
        digest(archive / k) != sha for k, sha in records["files"].items()
    ):
        raise ValueError("unmatched replay records")
    leaves = options(archive / "terminal-follow.csv")
    real = read_records(archive / "terminal-grid.csv")
    pred = read_records(archive / "terminal-predictions.csv")
    scores = csv_rows(archive / "scores.csv")
    rows = []
    games = records["rows"]
    if [q["seed"] for q in games] != list(range(1000, 1128)):
        raise ValueError("expected 128 unique completed games")
    for r in games:
        seed = r["seed"]
        actual = r["observed"]
        if not r["original_predicted_live"]:
            continue
        nodes = {}
        match = None
        for a in range(64):
            q = real[seed, a] | pred[seed, a]
            if not q["expanded"]:
                continue
            replies = leaves.pop((seed, a))
            nodes[a] = rank(q, replies)
            if a == r.get("first"):
                b = r["second"]
                if not r["replayed"] or not q["live_28"] or a == actual:
                    raise ValueError("different positive label")
                if b in replies:
                    match = dict(
                        a=a,
                        b=b,
                        predicted=bool(replies[b][0]),
                        actual=True,
                        gain=r["pair_gain"],
                        additional_wait_survived=r["also_live_55"],
                        predicted_gain=replies[b][2],
                        witness_value=0.15 * q["predicted_value"]
                        + 0.85 * replies[b][1],
                    )
        win, alt = decision(nodes, actual)
        if match:
            match["margin_vs_best"] = win["value"] - nodes[match["a"]]["value"]
            match["margin_vs_pair"] = win["value"] - match["witness_value"]
            if match["margin_vs_best"] < 0 or match["margin_vs_pair"] < 0:
                raise ValueError("invalid value ordering")
        rows.append(
            dict(
                seed=seed,
                turn=r["turn"],
                action=actual,
                nodes=list(nodes.values()),
                predicted_safe_both=win["live"] > 0,
                change_by_ratio=actual != alt["first"],
                survived_by_ratio=alt["first_live"],
                witness=match,
            )
        )
    if leaves:
        raise ValueError("unmatched second predictions")
    nodes = [q for r in rows for q in r["nodes"]]
    pairs = [q["witness"] for q in rows if q["witness"]]
    positive = [q for q in pairs if q["predicted"]]
    summary = dict(
        chosen=confusion(
            sum(q["turn"] for q in games),
            len(games),
            sum(int(scores["3:w1/7/28", q["seed"]]["mistakes"]) for q in games),
            len(rows),
        ),
        cases=len(rows),
        first=len(nodes),
        replies=sum(q["leaves"] for q in nodes),
        predicted_live_replies=sum(q["live"] for q in nodes),
        predicted_safe_both=sum(q["predicted_safe_both"] for q in rows),
        ranked_pairs=len(pairs),
        ranked_survivors=len(positive),
        strict_losses=sum(q["margin_vs_best"] > 0 for q in positive),
        additional_wait_survived=sum(q["additional_wait_survived"] for q in positive),
        change_by_ratio=sum(q["change_by_ratio"] for q in rows),
        survived_by_ratio=sum(q["survived_by_ratio"] for q in rows),
    )
    return dict(
        summary=summary,
        rows=rows,
        files=records["files"]
        | {
            source.name: digest(source),
            "terminal-follow.csv": digest(archive / "terminal-follow.csv"),
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = ap.parse_args()
    result = assess(args.folder, args.archive)
    write_json(args.folder / "terminal-rank.json", result)
    print(result["summary"])


if __name__ == "__main__":
    main()
