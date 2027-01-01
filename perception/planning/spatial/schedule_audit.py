"""Re-score frozen timing schedules as pairs. No optimization on these seeds."""

import argparse
import base64
from pathlib import Path

import numpy as np

from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import paired

from .stage_replay import csv_rows

ARMS = ("w1", "periodic", "danger", "3:w1")
SEEDS = range(1000, 1128)


def schedule(first, second):
    if set(second) != {
        (name + "/7/28", s) for name in ("periodic", "danger") for s in SEEDS
    }:
        raise ValueError("different schedule cohort")
    stats = {}
    scores = {}
    for arm in ARMS:
        original = first if arm in ("w1", "3:w1") else second
        games = [original[arm + "/7/28", s] for s in SEEDS]
        for r in games:
            choices = base64.b64decode(r["actions_b64"], validate=True)
            n = int(r["turns"])
            if (
                not n
                or len(choices) != n
                or max(choices) >= 64
                or r["end"] != "danger_line"
                or int(r["checks"]) < n
            ):
                raise ValueError("unexpected action or game limit")
            if arm in ("periodic", "danger") and not (
                0
                <= int(r["changed"])
                <= int(r["expanded"])
                <= (n // 4 if arm == "periodic" else n)
            ):
                raise ValueError("different expansion schedule")
        scores[arm] = [int(r["score"]) for r in games]
        calls = sum(int(r["checks"]) for r in games)
        turns = sum(int(r["turns"]) for r in games)
        stats[arm] = dict(
            mean=float(np.mean(scores[arm])),
            median=float(np.median(scores[arm])),
            calls=calls,
            turns=turns,
            calls_per_turn=calls / turns,
            changed=sum(int(r["changed"]) for r in games),
            birth=sum(bool(r["birth"]) for r in games),
            clear=sum(bool(r["clear"]) for r in games),
        )
    effects = {
        b + "-" + a: paired(scores[a], scores[b])
        for a, b in (
            ("periodic", "danger"),
            ("danger", "3:w1"),
            ("w1", "danger"),
            ("w1", "periodic"),
            ("w1", "3:w1"),
        )
    }
    return dict(n=len(SEEDS), arms=stats, effects=effects)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    a = ap.parse_args()
    other = a.csv.with_name("schedule.csv")
    report = schedule(csv_rows(a.csv), csv_rows(other))
    write_json(
        a.folder / "schedule-audit.json",
        dict(scores=digest(a.csv), schedule=digest(other), **report),
    )
    for k, row in report["arms"].items():
        print(k, row["mean"], row["calls_per_turn"], row["birth"], row["clear"])
    for k, row in report["effects"].items():
        print(k, row["delta"], row["ci"])
