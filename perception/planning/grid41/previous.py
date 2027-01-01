"""Paired exploratory analysis of the earlier Mac grid study, before neural training."""

import csv
import math
from pathlib import Path
from statistics import mean, stdev

from perception.data.schemas import digest
from planning.long_horizon.public_records import export
from planning.long_horizon.statistics import paired
from planning.spatial.stages import LIMITS

from .design import PUBLIC, read


def exposure(r):
    n = int(r["drops"])
    before, total = int(r["live_mass"]), int(r["total_mass"])
    if n <= 0 or total - before not in (1, 2, 4, 8, 16) or not n <= total <= 16 * n:
        raise ValueError("invalid game")
    b = int(r["first_watermelon"] or 0)
    q = {
        "score": int(r["score"]),
        "drops": n,
        "live_mass": before,
        "watermelon": int(bool(b)),
    }
    if not 0 <= b <= n:
        raise ValueError("invalid birth")
    for key in ("W", "WM", "WW"):
        t = int(r[key + "_drop"] or 0)
        if (
            not 0 <= t <= n
            or bool(t) != (total >= LIMITS[key])
            or (0 < t < n) != (before >= LIMITS[key])
            or (key == "W" and b and not 0 < t <= b)
        ):
            raise ValueError("changed material threshold")
        q[key + "_live"] = int(0 < t < n)
        q["after_" + key] = n - t if t else 0
    if not 0 <= q["after_WW"] <= q["after_WM"] <= q["after_W"] < n:
        raise ValueError("invalid nesting")
    q["through_W"] = n - q["after_W"]
    return q


def effect(x, y):
    # The Mac script used the t(127) half-width. Also retain a paired bootstrap.
    dif = [b - a for a, b in zip(x, y, strict=True)]
    d = mean(dif)
    half = 1.97882 * stdev(dif) / math.sqrt(len(dif))
    return {
        "mean": d,
        "t_ci": [d - half, d + half],
        "bootstrap": paired(x, y)["ci"],
        "wins": sum(v > 0 for v in dif),
        "ties": dif.count(0),
    }


def summarize(rows):
    seeds = range(730000, 730128)
    keys = [(s, b, k) for s in seeds for b in (41, 512) for k in (1, 2, 3)]
    raw = {(int(r["seed"]), int(r["bins"]), int(r["depth"])): r for r in rows}
    if len(rows) != len(raw) or set(raw) != set(keys):
        raise ValueError("missing grid game")
    data = {k: exposure(v) for k, v in raw.items()}
    for s in seeds:
        for tag in ("W", "WM", "WW"):
            times = {
                int(raw[s, b, k][tag + "_drop"])
                for b in (41, 512)
                for k in (1, 2, 3)
                if raw[s, b, k][tag + "_drop"]
            }
            if len(times) > 1:
                raise ValueError("different generated prefixes")
    m = list(next(iter(data.values())))
    out = {}
    for bins in ((41,), (512,), (41, 512)):
        arms = {
            k: {
                mtr: [mean(data[s, b, k][mtr] for b in bins) for s in seeds]
                for mtr in m
            }
            for k in (1, 2, 3)
        }
        out["both" if len(bins) == 2 else str(bins[0])] = {
            "means": {
                str(k): {metric: mean(v) for metric, v in a.items()}
                for k, a in arms.items()
            },
            "effects": {
                str(k) + "-" + str(k - 1): {
                    metric: effect(arms[k - 1][metric], arms[k][metric]) for metric in m
                }
                for k in (2, 3)
            },
        }
    out["resolution"] = {
        str(k): effect(*[[data[s, b, k]["score"] for s in seeds] for b in (41, 512)])
        for k in (1, 2, 3)
    }
    return out


def audit(folder: Path):
    src = folder / "grid-material.csv"
    if digest(src) != read(folder / "case-stock.json")["files"][src.name]:
        raise ValueError("changed source")
    with src.open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return {
        "rows_sha256": digest(src),
        "results": summarize(rows),
        "scope": "Post hoc, no policy update. Use 128 matched seeds. Average both resolutions per seed for the joint comparison. Zero subsequent drops for games that never reached a threshold. Nominal paired t(127) intervals and 10,000 paired bootstrap samples.",
    }


if __name__ == "__main__":
    export(PUBLIC / "grid-exposure.json", audit(PUBLIC))
