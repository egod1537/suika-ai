"""Select the recorded-screen pair from fresh P3 only. Keep sensor matches distinct."""

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from experiment_runtime.strategy_evaluation import SCREEN
from perception.data.schemas import digest
from planning.spatial.config import NAMES

from .curves import identity, profile, read
from .freeze import ANALYSIS, PROTOCOL
from .protocol import panel
from .public_records import check_ids, export, subset, table
from .publish_panels import check_selection

TAGS = {"b1": "d3", "b4": "sp-b4", "b6": "sp-b6", "b7": "c3"}
GEOMETRY = (
    "episode",
    "tick",
    "objects",
    "matched",
    "missing",
    "extra",
    "xy_error",
    "bad_type",
    "rejected",
    "e_reference",
    "e_estimated",
    *(k + "_absolute_error" for k in NAMES),
)
PUBLIC = (
    *GEOMETRY,
    "reference",
    "estimated",
    "both_drop",
    "identical",
    "within",
    "wait_flip",
    "delta_x",
    "total_variation",
    "sensor_ms",
)


def select(report, rows):
    """Recompute means from all 3 x 50 games. Extra seeds cannot change the choice."""
    seeds = ANALYSIS["long"]["train_seeds"]
    order = ANALYSIS["spatial"]["candidates"]
    if (
        report["panel"],
        report["replicate"],
        report["protocol"],
        report["analysis"],
    ) != ("stage", 2, digest_obj(PROTOCOL), digest_obj(ANALYSIS)):
        raise ValueError("selection requires fresh P3")
    by_pair = {(m["tag"], m["train_seed"]): m for m in report["models"]}
    if len(by_pair) != len(report["models"]):
        raise ValueError("duplicate actor")
    scores = defaultdict(dict)
    env = panel(PROTOCOL, "stage", replicate=2)
    for q in rows:
        train = int(q["train_seed"])
        tag = q["tag"]
        if tag not in TAGS.values() or train not in seeds:
            continue
        s = int(q["seed"])
        k = tag, train
        if (
            q["mode"] != "clean"
            or q["job"] != by_pair[k]["job"]
            or s in scores[k]
            or s not in env
        ):
            raise ValueError("wrong source or duplicate game")
        scores[k][s] = int(q["score"])
    means = {}
    for key, tag in TAGS.items():
        group = [scores[tag, t] for t in seeds]
        if any(set(v) != set(env) for v in group):
            raise ValueError("incomplete visual selection")
        mean = sum(sum(v.values()) for v in group) / (len(env) * len(seeds))
        if not math.isclose(
            mean, report["arms"][key + "-3"]["overall"]["mean"], abs_tol=1e-9
        ):
            raise ValueError("fresh score mismatch")
        means[key] = mean
    winner = max(order, key=means.__getitem__)
    models = {
        k: subset(by_pair[TAGS[k], seeds[0]], ("tag", "parent", "actor", "train_seed"))
        for k in ("b1", winner)
    }
    return dict(analysis=report["analysis"], means=means, winner=winner, models=models)


def selection(out):
    report = read(out / "fresh-spatial.json")
    check_selection("fresh-spatial", report)
    path = out / "fresh-spatial-games.csv"
    if digest(path) != report["games_sha256"]:
        raise ValueError("changed fresh measurements")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != report["games"]:
        raise ValueError("incomplete fresh measurements")
    return select(report, rows) | dict(games_sha256=report["games_sha256"])


def validate(rows, summary):
    if not rows or len({(r["episode"], r["tick"]) for r in rows}) != len(rows):
        raise ValueError("empty or duplicate windows")
    for q in rows:
        if (
            not q["both_drop"]
            or q["wait_flip"]
            or q["reference"] not in range(512)
            or q["estimated"] not in range(512)
            or q["identical"] != (q["reference"] == q["estimated"])
            or q["objects"] != q["missing"] + q["matched"]
            or not 0 <= q["bad_type"] <= q["matched"]
            or any(
                not math.isfinite(q[k]) or q[k] < 0
                for k in ("xy_error", "sensor_ms", "extra", "missing", "delta_x")
            )
            or not 0 <= q["total_variation"] <= 1 + 1e-6
        ):
            raise ValueError("invalid paired frame")

    def total(k):
        return sum(r[k] for r in rows)

    hits = total("matched")
    if (
        summary["windows"] <= 0
        or summary["unknown"] != summary["windows"] - len(rows)
        or summary["unknown"] < 0
        or summary["eligible"] != len(rows)
        or summary["episodes_with_estimate"] != len({r["episode"] for r in rows})
        or summary["both_drop"] != len(rows)
        or summary["missed"] != total("missing")
        or any(
            summary[k] != total(k) for k in ("objects", "matched", "extra", "rejected")
        )
    ):
        raise ValueError("visual denominators changed")
    expected = {
        k: total(k) / len(rows)
        for k in ("identical", "delta_x", "within", "wait_flip", "total_variation")
    }
    expected.update(
        coverage=len(rows) / summary["windows"],
        e_mae=sum(abs(r["e_reference"] - r["e_estimated"]) for r in rows) / len(rows),
        class_error=total("bad_type") / hits if hits else None,
        mean_position_error=total("xy_error") / hits if hits else None,
    )
    for k, v in expected.items():
        if v != summary[k] and (
            v is None
            or summary[k] is None
            or not math.isclose(summary[k], v, abs_tol=1e-9)
        ):
            raise ValueError("visual means changed")
    latency = np.percentile([r["sensor_ms"] for r in rows], [50, 95, 99])
    if not np.allclose(latency, summary["latency_ms"]) or any(
        not math.isclose(
            total(k + "_absolute_error") / len(rows),
            summary["component_mae"][k],
            abs_tol=1e-9,
        )
        for k in NAMES
    ):
        raise ValueError("visual timing or feature measurements changed")


def load(path):
    receipt, conf = identity(path)
    m = read(path / "manifest.json")["request"]
    data = read(path / "result.json")["result"]
    if (
        receipt["config"] != "nm-lh-screen"
        or data["observation"] != "paired-recording"
        or data["lookahead"] != 0
        or data["actor"] != m["checkpoint_id"]
        or m["dataset_id"] != SCREEN["id"]
        or conf["evaluation"]["source"] != SCREEN
    ):
        raise ValueError("different screen evaluation")

    def item(name):
        ref = receipt["artifacts"][name]
        f = path / ref["path"]
        if digest(f) != ref["sha256"] or receipt["files"][ref["path"]] != ref["sha256"]:
            raise ValueError("changed screen data")
        return f

    doc = read(item("paired-visual"))
    if doc["sensor"]["split"] != "val" or any(
        data[k] != v for k, v in doc["summary"].items()
    ):
        raise ValueError("inconsistent visual result")
    # Import Arrow apart from Torch on Windows.
    rows = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-c",
                "import json,sys,pyarrow.parquet as pq; print(json.dumps(pq.read_table(sys.argv[1],use_threads=False).to_pylist(),allow_nan=False))",
                str(item("estimated-actions")),
            ]
        )
    )
    validate(rows, doc["summary"])
    return (
        m["checkpoint_id"],
        doc,
        rows,
        dict(
            job=receipt["job"],
            git=receipt["git"],
            cost=profile(path),
            measurements=receipt["artifacts"]["estimated-actions"]["sha256"],
        ),
    )


def match_sensor(pair, evaluation):
    keys = ("tag", "train_seed", "actor", "parent")
    intended = {tuple(m[k] for k in keys) for m in pair["models"].values()}
    observed = [tuple(m[k] for k in keys) for m in evaluation["models"]]
    if (
        evaluation["panel"] != "sensor"
        or len(observed) != 2
        or set(observed) != intended
        or evaluation["analysis"] != pair["analysis"]
    ):
        raise ValueError("visual and perturbation policies differ")


def release(folder, out, pair, jobs):
    check_ids(jobs)
    sensor = out / "sensor.json"
    match_sensor(pair, read(sensor))
    expected = {}
    for name, model in pair["models"].items():
        rec, _ = identity(folder / model["parent"])
        ref = rec["artifacts"]["actor"]
        if ref["sha256"] != model["actor"]:
            raise ValueError("changed training actor")
        expected[ref["id"]] = name
    if len(expected) != len(jobs) or len(jobs) != 2:
        raise ValueError("expected matched pair")
    tables = []
    summaries = {}
    cohort = None
    for j in jobs:
        actor, doc, rows, receipt = load(folder / j)
        if actor not in expected:
            raise ValueError("wrong pair")
        arm = expected.pop(actor)
        features = [subset(r, GEOMETRY) for r in rows]
        identity_hash = digest_obj([doc["sensor"], features, doc["summary"]["windows"]])
        if cohort and identity_hash != cohort:
            raise ValueError("different paired windows")
        cohort = identity_hash
        tables.extend(dict(arm=arm, **subset(r, PUBLIC)) for r in rows)
        summaries[arm] = dict(**receipt, summary=doc["summary"])
    dest = out / "screen-windows.csv"
    export(dest, table(tuple(tables[0]), tables))
    export(
        out / "screen.json",
        dict(
            selection=pair,
            source=SCREEN["sha256"],
            sensor_sha256=digest(sensor),
            cohort=cohort,
            arms=summaries,
            rows_sha256=digest(dest),
            interpretation="Action sensitivity on paired recorded windows. Timings cover actor response to the estimate. No game score or detector latency.",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs", nargs="*")
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = cli.parse_args()
    pair = selection(args.out)
    print(json.dumps(pair, sort_keys=True))
    if args.jobs:
        release(args.folder, args.out, pair, args.jobs)
