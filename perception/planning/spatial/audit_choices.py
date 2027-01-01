"""Measure the change in chosen action from replacing greedy matching by exact."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import psutil

from perception.data.schemas import write_json
from planning.state import seed_for

from .config import StrategyConfig
from .evaluator import evaluate
from .futures import restore, step
from .observation import from_public
from .search import SCALE


def run(folder, limit):
    roots = json.loads((folder / "snapshots.json").read_bytes())
    audit = folder / "choice-audit"
    audit.mkdir(exist_ok=True)
    settings = StrategyConfig(pair_matching="exact")
    results = []
    sample = [r for r in roots if r["split"] == "val"][:limit]
    for row in sample:
        idx = row["index"]
        dst = audit / f"{idx:04}.json"
        if dst.exists():
            res = json.loads(dst.read_bytes())
            if (
                res["state_hash"] != row["state_hash"]
                or res["settings"] != settings.signature
            ):
                raise ValueError("stale choice audit")
        else:
            branch = json.loads((folder / "branches" / dst.name).read_bytes())
            if branch["snapshot"] != row["state_hash"]:
                raise ValueError("branch mismatch")
            trial = branch["trial"]
            env, p, _ = restore(row)
            danger = env.frame_state()["danger_line"]
            snap = env.snapshot("exact")
            e = []
            for i, a in enumerate(trial["options"]):
                env.restore(snap)
                env.reseed_future(
                    seed_for("spatial-chance", seed_for("spatial-branch", idx))
                )
                ob, r, terminal, _, _ = step(env, a)
                if r != trial["raw"][i] or bool(terminal) != trial["terminal"][i]:
                    raise ValueError("physics drift between matchers")
                e.append(
                    0.0
                    if terminal
                    else evaluate(from_public(ob, p, danger), settings).total
                )
            values = np.array(
                trial["raw"]
            ) / SCALE + settings.potential_scale * np.asarray(e)
            j = int(np.argmax(values))
            chosen = trial["options"].index(trial["g1"])
            res = dict(
                index=idx,
                state_hash=row["state_hash"],
                settings=settings.signature,
                greedy=trial["g1"],
                exact=trial["options"][j],
                regret=float(values[j] - values[chosen]),
                mae=float(np.mean(np.abs(np.asarray(e) - trial["e"]))),
            )
            write_json(dst, res)
        results.append(res)
        if len(results) % 8 == 0:
            print(len(results), idx, flush=True)
    if len(sample) != limit:
        raise ValueError("short choice audit")
    report = dict(
        count=len(results),
        choices_equal=sum(r["greedy"] == r["exact"] for r in results),
        mean_regret=float(np.mean([r["regret"] for r in results])),
        candidate_e_mae=float(np.mean([r["mae"] for r in results])),
    )
    write_json(folder / "choice-summary.json", report)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=64)
    args = ap.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    print(run(args.folder, args.count))
