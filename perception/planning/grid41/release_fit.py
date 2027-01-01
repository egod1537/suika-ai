"""Release collection and validation summaries separately, before the grid test."""

import argparse
import csv
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table

from .dataset import FIT, PARTS
from .design import DATA, PUBLIC, allocation, plan, read, sources
from .evaluate import validate_frozen


def rows(path):
    with path.open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def audit_collection(records):
    groups = allocation()
    expected = [(k, i, s) for k in PARTS for i, s in enumerate(groups[k])]
    parsed = [(q["split"], int(q["index"]), int(q["seed"])) for q in records]
    if parsed != expected:
        raise ValueError("incomplete or overlapping teacher episodes")
    output = {}
    for part in PARTS:
        data = [q for q in records if q["split"] == part]
        for row in data:
            n = int(row["drops"])
            a, b, c, d = [int(row[f"calls{k}"]) for k in (1, 2, 3, 4)]
            if (
                n < 1
                or a != 41 * n
                or not 0 <= b <= 30 * n
                or b % 10
                or not 0 <= 2 * c <= 3 * b
                or c % 15
                or not 0 <= 3 * d <= 10 * c
                or d % 10
                or not 0 <= int(row["changed"]) <= n
                or float(row["seconds"]) <= 0
                or any(not 0 <= int(row[k]) <= n for k in ("wrong_end", "wrong_reward"))
            ):
                raise ValueError("invalid aggregate search or outcome")
        keys = (
            "score",
            "drops",
            "ticks",
            "watermelons",
            "clears",
            "censored",
            "changed",
            "wrong_reward",
            "wrong_end",
            "calls1",
            "calls2",
            "calls3",
            "calls4",
        )
        values = {k: sum(int(r[k]) for r in data) for k in keys}
        values["calls"] = sum(values[f"calls{i}"] for i in (1, 2, 3, 4))
        values["seconds"] = sum(float(r["seconds"]) for r in data)
        output[part] = values | {
            "games": len(data),
            "max": max(int(r["score"]) for r in data),
        }
    return output


def audit_learning(records, validation_size):
    hp = read(FIT)
    expected = [f"d{depth}-{c['s']}" for c in plan()["init"] for depth in (2, 4)]
    result = {}
    if {r["id"] for r in records} != set(expected):
        raise ValueError("wrong controller set")
    for k in expected:
        block = [r for r in records if r["id"] == k]
        if [int(r["epoch"]) for r in block] != list(range(1, hp["epochs"] + 1)):
            raise ValueError("missing or unordered epoch")
        for row in block:
            if (
                not 0 <= float(row["top1"]) <= float(row["top3"]) <= 1
                or int(row["n"]) != validation_size
                or any(
                    not 0 < float(row[j]) < 1e9
                    for j in ("seconds", "loss", "objective", "lr")
                )
            ):
                raise ValueError("invalid validation statistic")
        best = min(block, key=lambda r: float(r["loss"]))
        result[k] = {
            "epoch": int(best["epoch"]),
            "loss": float(best["loss"]),
            "top1": float(best["top1"]),
            "top3": float(best["top3"]),
            "seconds": sum(float(q["seconds"]) for q in block),
        }
    return result


def publish(folder, exe, out):
    fingerprint = validate_frozen(folder, exe)
    frozen = read(folder / "students/frozen.json")
    provenance = read(folder / "public-features/collection.json")
    raw = folder / "public-features/collection.csv"
    if digest(raw) != provenance["collection"]:
        raise ValueError("changed teacher collection")
    sets = audit_collection(rows(raw))
    learning = []
    for q in frozen["policies"]:
        tag = q["meta"]["id"]
        record = read(folder / "students" / tag / "selection.json")
        learning.extend({"id": tag, **row} for row in record["history"])
    selected = audit_learning(learning, sets["validation"]["drops"])
    for q in frozen["policies"]:
        top = selected[q["meta"]["id"]]
        if top["epoch"] != q["epoch"] or top["loss"] != q["validation"]["loss"]:
            raise ValueError("wrong validation minimum")
    episodes = out / "grid41-collection.csv"
    dest = out / "grid41-learning.csv"
    export(episodes, raw.read_text(encoding="utf8"))
    export(dest, table(tuple(learning[0]), learning))
    export(
        out / "grid41-models.json",
        {
            "models": frozen,
            "selection": fingerprint,
            "training": sets,
            "best": selected,
            "plan": digest_obj(plan()),
            "fit": digest_obj(read(FIT)),
            "sources": sources(),
            "collection_csv": digest(episodes),
            "learning_csv": digest(dest),
            "scope": "Four-ply teacher games only. Both students learn on the same states. Selection uses held-out teacher choices. No test game used.",
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable", type=Path)
    ap.add_argument("--out", type=Path, default=PUBLIC)
    ap.add_argument("--folder", type=Path, default=DATA)
    args = ap.parse_args()
    publish(args.folder, args.executable, args.out)
