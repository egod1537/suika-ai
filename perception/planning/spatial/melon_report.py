"""Validate and summarize 64-bin sweeps. No deployment or score inference."""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import cluster_mean

from .melon_boundary import FLAGS, PLAN, WIDTH, inputs
from .score_balance import by_kind
from .stage_replay import read

FULL = (1 << WIDTH) - 1
NUMBERS = (
    "seed",
    "drop",
    "hold",
    "action",
    "visible_anchor",
    "second_anchor",
    "token",
    "mass",
    "melons",
    "pineapples",
)


def decode(r):
    row = dict(r)
    for k in NUMBERS:
        row[k] = int(row[k])
    row["near"] = int(row["near"]) if row["near"] not in (None, "") else None
    row["points"] = list(map(int, row["points"].split()))
    if len(row["points"]) != WIDTH or min(row["points"]) < 0:
        raise ValueError("incomplete branch scores")
    for k in FLAGS:
        if re.fullmatch("[0-9a-f]{16}", row[k]) is None:
            raise ValueError("not a complete action mask")
        row[k] = int(row[k], 16)
    if (
        row["action"] not in range(WIDTH)
        or row["token"] not in range(5)
        or row["hold"] not in (0, 28, 55)
        or row["melons"] not in (0, 1)
        or row["pineapples"] < 0
        or not row["root"]
        or (row["near"] in range(WIDTH)) != (row["melons"] == 1)
        or row["safe_watermelon"] != row["watermelon"] & row["live"]
        or row["watermelon"] & ~row["second"]
        or row["own_watermelon"] & ~(row["own_melon"] & row["watermelon"])
        or row["melons"] == 1
        and row["own_melon"] & ~row["second"]
        or any(row[k] not in (0, 1) for k in ("visible_anchor", "second_anchor"))
        or not (row["visible_anchor"] or row["second_anchor"])
        or row["visible_anchor"]
        and (row["melons"] != 1 or row["pineapples"] < 2 or row["mass"] < 1024)
    ):
        raise ValueError("inconsistent anchor or branch")
    for i, p in enumerate(row["points"]):
        minimum = 45 * (2 - row["melons"]) * bit(row, "second", i) + 55 * bit(
            row, "watermelon", i
        )
        if p < minimum:
            raise ValueError("merge points missing")
    return row


def bit(r, k, b):
    return r[k] >> b & 1


def completion(q):
    counts = by_kind(
        [int(q[f"in_{k}"]) for k in range(5)], [int(q[f"end_{k}"]) for k in range(11)]
    )
    if counts[8] < 2:
        return None
    return int(q["pair_drop"] or q["first_high_stage_drop"] or q["drops"])


def audit(raw, stock):
    anchors = {"visible": [], "second": []}
    expected = {k: completion(q) for k, q in stock.items()}
    seen = {k: set() for k in anchors}
    physical = {}
    for v in raw:
        r = decode(v)
        code = (r["arm"], r["seed"])
        q = stock[code]
        when = expected[code]
        turn = r["drop"]
        if (
            not 1 <= turn <= int(q["drops"])
            or int(q["arm"].rsplit("/", 1)[1]) != r["hold"]
            or bit(r, "live", r["action"]) != int(turn < int(q["drops"]))
            or bool(r["second_anchor"]) != (turn == when)
            or when is not None
            and turn > when
            or r["second_anchor"] != bit(r, "second", r["action"])
            or bit(r, "watermelon", r["action"])
            != int(str(turn) == q["first_high_stage_drop"])
            or r["mass"] + (1 << r["token"]) > int(q["total_mass"])
            or r["visible_anchor"]
            and int(q["closest_need"] or 100) > 2
        ):
            raise ValueError("different original episode")
        fingerprint = (r["root"], r["hold"])
        prices = tuple(r[k] for k in (*FLAGS, "points", "token", "mass", "near"))
        if physical.setdefault(fingerprint, prices) != prices:
            raise ValueError("different outcomes on an identical state")
        for k, group in anchors.items():
            if r[k + "_anchor"]:
                if code in seen[k]:
                    raise ValueError("repeated anchor")
                seen[k].add(code)
                group.append(r)
    required = {k for k, t in expected.items() if t is not None}
    must_show = {k for k, q in stock.items() if q["closest_need"] == "2"}
    if required != seen["second"] or not must_show <= seen["visible"]:
        raise ValueError("missing members")
    return anchors


def summary(rows):
    near = [r for r in rows if r["near"] is not None]
    out = {
        "n": len(rows),
        "seeds": len({r["seed"] for r in rows}),
        "unique_states_with_hold": len({(r["root"], r["hold"]) for r in rows}),
        "near_n": len(near),
        "at_least_one_pineapple": sum(r["pineapples"] > 0 for r in rows),
        "both_anchors": sum(r["visible_anchor"] and r["second_anchor"] for r in rows),
        "total_slots": len(rows) * WIDTH,
    }
    for k in FLAGS:
        counts = Counter(r[k].bit_count() for r in rows)
        by_root = [bit(r, k, r["action"]) for r in rows]
        out[k] = {
            "recorded": sum(by_root),
            "recorded_seeds": len({r["seed"] for r in rows if bit(r, k, r["action"])}),
            "slots": sum(r[k].bit_count() for r in rows),
            "none": counts[0],
            "every": counts[WIDTH],
            "any": len(rows) - counts[0],
            "changed_if_reaimed": len(rows) - counts[0] - counts[WIDTH],
            "recorded_missed": sum(
                r[k] != 0 and not bit(r, k, r["action"]) for r in rows
            ),
            "nearest": sum(bit(r, k, r["near"]) for r in near),
            "recorded_when_near_defined": sum(bit(r, k, r["action"]) for r in near),
            "count_histogram": {str(i): counts[i] for i in sorted(counts)},
        }
    for k in ("second", "safe_watermelon", "live"):
        if near:
            out[k]["near_minus_recorded"] = cluster_mean(
                [r["seed"] for r in near],
                [bit(r, k, r["near"]) - bit(r, k, r["action"]) for r in near],
            )
    return out


def describe(rows, stock):
    groups = audit(rows, stock)
    result = {}
    for k, rs in groups.items():
        result[k] = {
            "all": summary(rs),
            "by_hold": {
                str(h): summary([r for r in rs if r["hold"] == h]) for h in (0, 28, 55)
            },
        }
    return result


def publish(folder, out, scores):
    sig, _, stock, profile = inputs(scores, out)
    raw = []
    for seed in range(1000, 1128):
        item = read(folder / f"{seed}.json")
        if (
            item["signature"] != sig
            or item["seed"] != seed
            or item["sha"] != digest_obj(item["records"])
            or any(r["seed"] != seed for r in item["records"])
        ):
            raise ValueError("unverified seed")
        raw.extend(item["records"])
    data = describe(raw, stock)
    path = out / "melon-boundary.csv"
    export(path, table(tuple(raw[0]), raw))
    with path.open(encoding="utf8", newline="") as src:
        if describe(list(csv.DictReader(src)), stock) != data:
            raise ValueError("public data changed")
    export(
        path.with_suffix(".json"),
        data
        | {
            "catalog": digest_obj(read(PLAN)),
            "signature": sig,
            "profile": profile,
            "episodes": len(stock),
            "probes": len(raw) * WIDTH,
            "rows_sha256": digest(path),
            "stock_sha256": digest(out / "stock-study.csv"),
            "scope": "The second-melon sample is retrospectively selected. The visible sample is identified before the drop. A root in both views is probed just once. Each 16-digit hexadecimal field is a success bitmask with bit 0 at bin 0. Points are ordered from bin 0 to 63. The nearest column uses the existing melon's horizontal coordinate. These are single-drop results only. Intervals are nominal, blocked by starting seed.",
        },
    )
    for k, v in data.items():
        block = v["all"]
        print(k, block["n"], block["seeds"], block["unique_states_with_hold"])
        for flag in FLAGS:
            q = block[flag]
            print(
                flag, *[q[m] for m in ("recorded", "any", "every", "nearest", "slots")]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument(
        "--folder", type=Path, default=Path("runtime/spatial/melon-boundary")
    )
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.folder, args.out, args.scores)
