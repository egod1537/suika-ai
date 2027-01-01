"""Explain how often students follow the deeper choice on validation episodes.

Run only after the six checkpoints have been selected. All positions come from
the four-ply teacher, including the two-ply label. An unsafe label here is the
predictor's warning, not an observed loss on a counterfactual path.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table

from .actor import load
from .dataset import dataset
from .design import DATA, PUBLIC, allocation, plan, read
from .release_fit import rows

FIELDS = (
    "drops",
    "changed",
    "same_pick",
    "two_at_change",
    "four_at_change",
    "neighbour_four",
    "warning",
    "two_at_agreement",
    "student_delta",
)


def counts(two, four, a, b, risky):
    n = len(two)
    if not n or any(
        z.shape != (n,) or z.dtype.kind not in "iu" or z.min() < 0 or z.max() >= 41
        for z in (two, four, a, b)
    ):
        raise ValueError("invalid 41-bin choices")
    if risky.shape != (n, 41) or risky.dtype != np.bool_:
        raise ValueError("invalid danger masks")
    diff = two != four
    active = (~risky).any(1)
    if any((risky[np.arange(n), y] & active).any() for y in (two, four)):
        raise ValueError("ignored a predicted live action")
    for d, x in ((2, a), (4, b)):
        yield {
            "depth": d,
            "drops": n,
            "changed": int(diff.sum()),
            "same_pick": int((x == (two if d == 2 else four)).sum()),
            "two_at_change": int(((x == two) & diff).sum()),
            "four_at_change": int(((x == four) & diff).sum()),
            "neighbour_four": int(((np.abs(x - four) <= 1) & diff).sum()),
            "warning": int((active & risky[np.arange(n), x]).sum()),
            "two_at_agreement": int(((x == two) & ~diff).sum()),
            "student_delta": int((a != b).sum()),
        }


def aggregate(data):
    parents = [q["s"] for q in plan()["init"]]
    seeds = allocation()["validation"]
    obs = {}
    group = {}
    for record in data:
        i, d, s = [int(record[k]) for k in ("index", "depth", "parent")]
        key = (i, d, s)
        if (
            d not in (2, 4)
            or s not in parents
            or i not in range(len(seeds))
            or key in obs
            or int(record["seed"]) != seeds[i]
        ):
            raise ValueError("invalid assignment")
        r = {k: int(record[k]) for k in FIELDS}
        n, c = r["drops"], r["changed"]
        if (
            n <= 0
            or not 0 <= c <= n
            or not 0 <= r["two_at_agreement"] <= n - c
            or not 0 <= r["four_at_change"] <= r["neighbour_four"] <= c
            or not 0 <= r["two_at_change"] <= c - r["four_at_change"]
            or r["same_pick"]
            != r["two_at_agreement"]
            + r["two_at_change" if d == 2 else "four_at_change"]
            or not 0 <= r["warning"] <= n
            or not 0 <= r["student_delta"] <= n
            or group.setdefault(i, (n, c)) != (n, c)
        ):
            raise ValueError("impossible teacher or match counts")
        obs[key] = r
    if len(obs) != len(seeds) * len(parents) * 2:
        raise ValueError("incomplete students")
    if any(
        obs[i, 2, s]["student_delta"] != obs[i, 4, s]["student_delta"]
        for i in range(len(seeds))
        for s in parents
    ):
        raise ValueError("different student disagreement counts")
    sums = {}
    for d in (2, 4):
        parts = {s: [obs[i, d, s] for i in range(len(seeds))] for s in parents}
        totals = {k: sum(r[k] for v in parts.values() for r in v) for k in FIELDS}
        sums[str(d)] = totals | {
            "per_parent": {
                str(s): {k: sum(r[k] for r in v) for k in FIELDS}
                for s, v in parts.items()
            }
        }
    return {
        "positions": sum(n for n, c in group.values()),
        "different_labels": sum(c for n, c in group.values()),
        "parents": parents,
        "students": sums,
    }


@torch.inference_mode()
def audit(folder, out):
    torch.set_num_threads(1)
    meta = read(out / "grid41-models.json")
    lock = read(folder / "students/frozen.json")
    if digest_obj(lock) != meta["selection"]:
        raise ValueError("different model set")
    held = dataset(folder, "validation")
    games = [
        r for r in rows(out / "grid41-collection.csv") if r["split"] == "validation"
    ]
    records = []
    for j, p in enumerate(plan()["init"]):
        pred = []
        for depth in (2, 4):
            name = f"d{depth}-{p['s']}"
            expected = next(d for d in lock["policies"] if d["meta"]["id"] == name)
            student, _ = load(
                folder / "students" / name / "policy.pt", expected["sha256"]
            )
            chosen = []
            for x in held["x"].split(192):
                features = torch.cat([x[:, :, :50], x[:, :, 50 + j : 51 + j]], -1)
                chosen.append(student.ranker(features)[0].argmax(1))
            y = torch.cat(chosen)
            top1 = (y == held[f"a{depth}"]).sum().item() / len(y)
            if top1 != expected["validation"]["top1"]:
                raise ValueError("different validation prediction")
            pred.append(y.numpy())
        offset = 0
        for r in games:
            seg = slice(offset, offset + int(r["drops"]))
            for summary in counts(
                held["a2"][seg].numpy(),
                held["a4"][seg].numpy(),
                pred[0][seg],
                pred[1][seg],
                held["one"][seg].numpy() < -1e5,
            ):
                records.append(
                    {
                        "parent": p["s"],
                        "index": int(r["index"]),
                        "seed": int(r["seed"]),
                        **summary,
                    }
                )
            offset = seg.stop
        if offset != len(held["x"]):
            raise ValueError("wrong episode boundaries")
    result = aggregate(records)
    if (
        result["positions"] != meta["training"]["validation"]["drops"]
        or result["different_labels"] != meta["training"]["validation"]["changed"]
    ):
        raise ValueError("wrong teacher totals")
    dest = out / "grid41-imitation.csv"
    export(dest, table(tuple(records[0]), records))
    export(
        dest.with_suffix(".json"),
        result
        | {
            "selection": meta["selection"],
            "rows_sha256": digest(dest),
            "scope": "Descriptive validation only. These same teacher episodes were used to select epochs. Each student sees the same positions for each of three parent models. A warning means the at-rest first-drop forecast would lose while another candidate was predicted live.",
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=PUBLIC)
    opts = ap.parse_args()
    audit(opts.folder, opts.out)
