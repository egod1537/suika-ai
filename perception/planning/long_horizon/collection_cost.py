"""Audit the spatial reward pass timed within actual Mac rollout collection.

spatial_s starts inside shape_rollout and ends after the reward update. It does
not include computation of the other logged summary statistics after that timer.
The denominator is observed collection time excluding that measured interval.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest

from .curves import read, read_lines
from .freeze import ANALYSIS, PROTOCOL
from .public_records import check_ids, export, subset, table

TIMES = ("spatial_s", "collect_s", "physics_s", "actor_s", "learner_s")
FIELDS = ("epoch", "decisions", "drops", "physics_ticks", *TIMES)


def records(model, epochs):
    design = model["design"]
    batch = PROTOCOL["decision_batch"]
    strategy = model["run"]["strategy"]
    if (
        strategy["feature_mode"] != "none"
        or design["stage"] not in (3, 4)
        or [e["epoch"] for e in epochs]
        != list(range(design["begin_epoch"] + 1, design["end_epoch"] + 1))
    ):
        raise ValueError("expected complete ordinary input training segment")
    output = []
    for e in epochs:
        if (
            e["decisions"] != e["epoch"] * batch
            or e["drops"] != batch
            or e["errors"]
            or e["invalid"]
            or e["physics_ticks"] < batch
            or not all(np.isfinite(e[t]) and e[t] > 0 for t in TIMES)
            or not e["spatial_s"] < e["collect_s"]
        ):
            raise ValueError("unusable collection timing")
        output.append(
            dict(
                job=model["job"],
                stage=design["stage"],
                arm=design["arm"],
                reward=strategy["reward_mode"],
                train_seed=model["seed"],
                **subset(e, FIELDS),
            )
        )
    return output


def describe(rows):
    if not rows or len({(r["job"], r["epoch"]) for r in rows}) != len(rows):
        raise ValueError("missing or duplicated epochs")
    costs = {k: np.asarray([e[k] for e in rows]) for k in TIMES}
    n = sum(e["drops"] for e in rows)
    spatial = costs["spatial_s"]
    other = costs["collect_s"] - spatial
    if (other <= 0).any() or n <= 0:
        raise ValueError("nonpositive measurement")

    def describe_quantiles(y):
        return dict(
            zip(
                ("p50", "p95", "p99"),
                np.percentile(y, [50, 95, 99]).tolist(),
                strict=True,
            )
        )

    return dict(
        jobs=len({e["job"] for e in rows}),
        epochs=len(rows),
        decisions=n,
        ticks=sum(e["physics_ticks"] for e in rows),
        sums={k: float(v.sum()) for k, v in costs.items()},
        ratio=describe_quantiles(spatial / other),
        pooled_ratio=float(spatial.sum() / other.sum()),
        per_drop_us=describe_quantiles(
            1e6 * spatial / np.asarray([e["drops"] for e in rows])
        ),
    )


def publish(folder, out):
    src = out / "training-runs.json"
    training = read(src)
    if training["analysis"] != digest_obj(ANALYSIS) or training[
        "protocol"
    ] != digest_obj(PROTOCOL):
        raise ValueError("different release plan")
    check_ids([m["job"] for m in training["models"]])
    rows = []
    by_stage = defaultdict(list)
    for model in training["models"]:
        path = folder / model["job"] / "epochs.jsonl"
        if digest(path) != model["hashes"]["metrics"]:
            raise ValueError("changed measured costs")
        segment = records(model, read_lines(path))
        rows.extend(segment)
        for e in segment:
            by_stage[f"p{e['stage']}-{e['reward']}"].append(e)
    info = describe(rows)
    per = {k: describe(v) for k, v in by_stage.items()}
    dest = out / "collection-cost.csv"
    export(dest, table(tuple(rows[0]), rows))
    export(
        dest.with_suffix(".json"),
        dict(
            totals=info,
            groups=per,
            rows_sha256=digest(dest),
            training_sha256=digest(src),
            ratio_definition="spatial_s / (collect_s - spatial_s) per 2048-decision collection. The timer excludes later statistics. This is a measured share relative to other collection work, not paired single-step overhead.",
        ),
    )
    print(
        info["jobs"],
        info["epochs"],
        info["decisions"],
        info["ratio"],
        info["per_drop_us"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.folder, args.out)
