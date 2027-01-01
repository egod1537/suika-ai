"""Compare fixed validation scores at the same observed decision, tick or time budget.

Use one common interval for all arms and all training seeds within each cohort.
A score is held to the next validation. No backward fill or extrapolation.
The area calculation retains every environment column until the bootstrap.
"""

import argparse
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest

from .curves import AXES, OUTCOMES, common_budget, read
from .figures import read_fixed
from .freeze import ANALYSIS, CORE, PROTOCOL
from .protocol import checkpoints, panel
from .public_records import export, table
from .statistics import paired

ADDED = ("added_decisions", "added_drops", "added_ticks", "elapsed_s")
TOTAL = ("total_decisions", "total_drops", "total_ticks", "total_wall_s")
LONG = tuple(ANALYSIS["long"]["train_seeds"])
ORDER = tuple(ANALYSIS["spatial"]["seed_order"])
SPATIAL = ("b1", "b4", "b6", "b7")
FILES = ("training-runs.json", "training-checkpoints.csv", "training-fixed.csv")


def load(folder):
    meta = read(folder / FILES[0])
    if (
        meta["analysis"] != digest_obj(ANALYSIS)
        or meta["protocol"] != digest_obj(PROTOCOL)
        or meta["fixed_seeds"] != panel(PROTOCOL, "val")
    ):
        raise ValueError("different protocol or environment seeds")
    ids, series = read_fixed(folder, "training")
    if len(ids) != len(meta["models"]):
        raise ValueError("duplicate training job")
    groups = {}
    for job, m in ids.items():
        d = m["design"]
        phase = d["stage"]
        arm = d["arm"]
        s = m["seed"]
        if (
            phase not in (3, 4)
            or d["selection"] != "fixed_last"
            or d["end_epoch"] != PROTOCOL["stage_epochs"][phase - 1]
            or arm not in (*CORE, *SPATIAL)
            or (arm in CORE and s not in LONG)
            or (arm in SPATIAL and (phase != 3 or s not in ORDER))
        ):
            raise ValueError("unplanned training trace")
        key = (phase, arm, s)
        if key in groups:
            raise ValueError("duplicate checkpoint source")
        rows = []
        for r in series[job]:
            epoch = int(r["epoch"])
            item = {k: float(r[k]) for k in (*AXES, *OUTCOMES)}
            item.update(
                checkpoint=r["checkpoint"],
                epoch=epoch,
                scores=r["scores"],
                # Checkpoint files also include per-job metadata.
                # Compare the hashes of the actual tensors at initialization.
                initial=tuple(
                    m["run"]["initialization"][k] for k in ("actor_hash", "model_hash")
                )
                if epoch == 0
                else None,
            )
            expected = epoch * PROTOCOL["decision_batch"]
            pre = PROTOCOL["s0_decisions"] if arm in ("a", "b") else 0
            if (
                r["arm"] != arm
                or int(r["train_seed"]) != s
                or int(r["censored"])
                or item["added_drops"] != expected
                or item["added_decisions"] != expected
                or item["total_drops"] != expected + pre
                or item["total_decisions"] != expected + pre
                or len(item["scores"]) != len(meta["fixed_seeds"])
            ):
                raise ValueError("incomparable validation row")
            rows.append(item)
        groups[key] = rows
    return groups


def sequence(groups, phase, a, s):
    rows = groups[3, a, s].copy()
    if phase == 4:
        rows += groups[4, a, s]
    until = PROTOCOL["stage_epochs"][phase - 1]
    if [r["epoch"] for r in rows] != checkpoints(PROTOCOL, until):
        raise ValueError("missing checkpoint or repeated stage boundary")
    return rows


def cohorts(groups):
    phases = {p for p, _, _ in groups}
    if not phases or 3 not in phases or not phases <= {3, 4}:
        raise ValueError("missing stage")
    for phase in sorted(phases):
        if any((phase, a, s) not in groups for s in LONG for a in CORE):
            raise ValueError("incomplete primary comparison")
        data = {
            a + str(phase): [sequence(groups, phase, a, s) for s in LONG] for a in CORE
        }
        for left, right in (("a", "b"), ("d", "c")):
            for i in range(len(LONG)):
                x, y = [data[name + str(phase)][i][0] for name in (left, right)]
                if x["initial"] != y["initial"] or not np.array_equal(
                    x["scores"], y["scores"]
                ):
                    raise ValueError("unmatched initial actors")
        pairs = [(a + str(phase), b + str(phase)) for a, b in (("a", "b"), ("d", "c"))]
        yield f"added-p{phase}", LONG, data, pairs, ADDED
    if 4 in phases:
        data = {
            t: [sequence(groups, int(t[-1]), t[0], s) for s in LONG]
            for t in ("a3", "b3", "c4", "d4")
        }
        yield "total", LONG, data, ANALYSIS["long"]["equal_total"], TOTAL
    extra = {(a, s) for phase, a, s in groups if phase == 3 and a in SPATIAL}
    if not extra:
        return
    mapping = {("b1", s): "d" for s in LONG}
    mapping.update({("b7", s): "c" for s in LONG})
    if set(mapping) & extra:
        raise ValueError("duplicate reused training pair")
    mapping.update({(a, s): a for a, s in extra})
    for n in (3, 5):
        seeds = ORDER[:n]
        arms = [a for a in SPATIAL if all((a, s) in mapping for s in seeds)]
        if not {"b1", "b4", "b7"} <= set(arms) or (n == 3 and "b6" not in arms):
            raise ValueError("incomplete spatial comparison")
        data = {a: [sequence(groups, 3, mapping[a, s], s) for s in seeds] for a in arms}
        for i in range(n):
            if len({r[i][0]["initial"] for r in data.values()}) != 1 or not all(
                np.array_equal(v[i][0]["scores"], data["b1"][i][0]["scores"])
                for v in data.values()
            ):
                raise ValueError("different random initialization")
        yield f"spatial-{n}", seeds, data, [("b1", a) for a in arms if a != "b1"], ADDED


def sample(run, axis, x0, x1, check):
    times = np.asarray([q[axis] for q in run], float)
    values = np.asarray([q["scores"] for q in run], float)
    if not times[0] <= x0 < x1 <= times[-1] or np.any(np.diff(times) < 0):
        raise ValueError("outside common interval")
    index = int(np.searchsorted(times, x1, side="right")) - 1
    width = np.maximum(0, np.minimum(times[1:], x1) - np.maximum(times[:-1], x0))
    area = width @ values[:-1] / (x1 - x0)
    if (
        check["epoch"] != run[index]["epoch"]
        or not np.isclose(values[index].mean(), check["outcome"]["mean"])
        or not np.isclose(area.mean(), check["normalized_auc"]["mean"])
    ):
        raise ValueError("validation area disagrees with episode integrals")
    return values[index], area


def matched(label, seeds, data, pairs, axis):
    keys = [(a, i) for a in data for i in range(len(seeds))]
    traces = [data[a][i] for a, i in keys]
    if (
        axis.endswith(("decisions", "drops"))
        and len({q[-1][axis] for q in traces}) != 1
    ):
        raise ValueError("different intended number of decisions")
    common = common_budget(traces, axis)
    if common is None or common["last"] <= common["first"]:
        return {"axis": axis, "status": "no_common_interval"}, []
    lo, hi = common["first"], common["last"]
    values = {}
    models = []
    for (a, i), run, verified in zip(keys, traces, common["runs"], strict=True):
        if verified["normalized_auc"] is None:
            raise ValueError("missing observations")
        values[a, i] = sample(run, axis, lo, hi, verified)
        models.append(
            {
                "arm": a,
                "training_seed": seeds[i],
                "checkpoint": verified["checkpoint"],
                "epoch": verified["epoch"],
                "lag": verified["lag"],
                "at": verified["at"],
                "mean": verified["outcome"]["mean"],
                "auc": verified["normalized_auc"]["mean"],
            }
        )
    rows = []
    contrasts = {}
    for left, right in pairs:
        line = {
            "cohort": label,
            "axis": axis,
            "first": lo,
            "last": hi,
            "base": left,
            "new": right,
            "training_seeds": len(seeds),
            "environment_seeds": len(traces[0][0]["scores"]),
        }
        pair = contrasts.setdefault(right + "-" + left, {})
        for j, k in enumerate(("score", "auc")):
            v, w = [
                np.stack([values[a, i][j] for i in range(len(seeds))])
                for a in (left, right)
            ]
            effect = paired(v, w)
            pair[k] = effect
            line.update(
                {
                    k + "_base": float(v.mean()),
                    k + "_new": float(w.mean()),
                    k + "_delta": effect["delta"],
                    k + "_low": effect["ci"][0],
                    k + "_high": effect["ci"][1],
                }
            )
        line["max_lag"] = max(m["lag"] for m in models if m["arm"] in (left, right))
        rows.append(line)
    return {
        "axis": axis,
        "status": "observed",
        "range": [lo, hi],
        "models": models,
        "pairs": contrasts,
    }, rows


def calculate(groups):
    details = {}
    lines = []
    for label, seeds, data, pairs, axes in cohorts(groups):
        results = {}
        for axis in axes:
            info, rows = matched(label, seeds, data, pairs, axis)
            results[axis] = info
            lines.extend(rows)
        # Fixed hold always produces one decision per drop.
        if results[axes[0]]["pairs"] != results[axes[1]]["pairs"]:
            raise ValueError("drop and decision estimates diverge")
        details[label] = results
    return details, lines


def release(folder):
    details, rows = calculate(load(folder))
    path = folder / "matched-budget.csv"
    export(path, table(tuple(rows[0]), rows))
    export(
        path.with_suffix(".json"),
        {
            "cohorts": details,
            "rows_sha256": digest(path),
            "inputs": {name: digest(folder / name) for name in FILES},
            "scope": "Fixed validation only. Within each cohort use the intersection of observed budgets for every model and training seed. Last observation held forward. AUC is average raw score over that interval, not cumulative reward. Crossed training and environment bootstrap conditional on observed costs. No timing resampling or policy selection. Added and total axes are distinct.",
        },
    )
    print("matched budgets", list(details), len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("../docs/research/v01"))
    release(parser.parse_args().folder)
