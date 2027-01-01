"""Post-hoc stage value probes. Keep entire fruit sequences in the same fold.

Labels never feed PPO, action ranking, training rewards or locked model choice.
All model comparisons use the same samples and fixed regularization. Precision
and AUC are descriptive, and intervals condition on out-of-fold predictions.
"""

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import cluster_mean

from .config import NAMES
from .diagnostics import from_rows
from .evaluator import evaluate
from .stages import WINDOWS, labels

FOLDS = 8
PENALTY = 4.0


@lru_cache(maxsize=1)
def board_height():
    return json.loads(CLASSIC.read_bytes())["board_height"]


def features(entry):
    """Features measurable at first eligibility. No IDs, hidden rotation or simulated future."""
    b = entry["board"]
    w, h, r = b["width"], b["height"], b["radii"]
    pieces = [(i, k, x * w, y * h) for i, (x, y, k, _, _) in enumerate(b["objects"])]
    scene = from_rows(
        pieces, current=b["current"], upcoming=b["next"], tick=entry["ticks"]
    )
    if (
        tuple(r) != scene.radii
        or not math.isclose(w, scene.width)
        or not math.isclose(h, board_height())
    ):
        raise ValueError("unexpected board dimensions")
    spatial = evaluate(scene)
    v = spatial.diagnostics
    counts = Counter(k for _, k, x, y in pieces)
    units = sum(n << k for k, n in counts.items())
    big = [obj for obj in pieces if obj[1] >= 9]
    under = {
        (i, k)
        for _, j, u, vv in big
        for i, k, x, y in pieces
        if k < j and abs(x - u) < r[j] and y < vv
    }
    floor = [max(0.0, y - r[k]) for _, k, x, y in big]
    wall = [max(0.0, min(w - x, x) - r[k]) for _, k, x, y in big]
    speed = [math.hypot(vx, vy) for _, _, _, vx, vy in b["objects"]]
    prefix = [entry["drop"], units, entry["score"]]
    composition = (
        prefix
        + [len(pieces)]
        + [counts[k] for k in range(len(r))]
        + [float(b[key] == k) for key in ("current", "next") for k in range(5)]
    )
    shape = composition + [spatial.features[k] for k in NAMES]
    support = [
        len(under),
        sum(1 << k for _, k in under),
        min(floor, default=h),
        min(wall, default=w),
        int(any(a <= 0.23 and c <= 0.23 for a, c in zip(floor, wall, strict=True))),
        v["margin"],
        b["danger"],
        max(speed, default=0.0),
        sum(speed),
    ]
    return dict(
        progress=prefix,
        composition=composition,
        spatial=shape,
        support_motion=shape + support,
    )


def folds(seeds):
    # Grouped on complete environment streams. All methods and horizons stay together.
    unique = np.unique(seeds)
    np.random.default_rng(387447).shuffle(unique)
    idx = {int(s): j % FOLDS for j, s in enumerate(unique)}
    if len(unique) < FOLDS:
        raise ValueError("insufficient independent seeds")
    return np.asarray([idx[int(s)] for s in seeds])


def oof(values, labels, fold):
    x = np.asarray(values, dtype=float)
    y = np.asarray(labels, dtype=float)
    if (
        x.ndim != 2
        or y.ndim != 1
        or len(x) != len(y)
        or fold.shape != y.shape
        or not np.isfinite(x).all()
        or not set(y) <= {0.0, 1.0}
    ):
        raise ValueError("bad value probe")
    result = np.full(y.shape, np.nan)
    for i in range(FOLDS):
        test = fold == i
        ref = ~test
        z = y[ref]
        if not test.any() or not z.size or z.min() == z.max():
            raise ValueError("empty or single-class fitting fold")
        center = x[ref].mean(axis=0)
        sd = x[ref].std(axis=0)
        std = (x - center) / np.where(sd > 1e-9, sd, 1.0)
        data = np.column_stack([np.ones(len(y)), std])
        train = data[ref]

        def obj(theta):
            logits = train @ theta
            err = expit(logits) - z
            loss = (
                np.logaddexp(0, logits).sum()
                - z @ logits
                + PENALTY * 0.5 * (theta[1:] @ theta[1:])
            )
            grad = train.T @ err
            grad[1:] += PENALTY * theta[1:]
            return loss, grad

        m = minimize(
            obj,
            np.zeros(data.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 400, "ftol": 1e-10},
        )
        if not m.success:
            raise ValueError("value probe did not converge")
        result[test] = expit(data[test] @ m.x)
    if not np.isfinite(result).all():
        raise ValueError("incomplete cross fitting")
    return result


def auc(y, p):
    positive = y.astype(bool)
    n = positive.sum()
    if not 0 < n < len(y):
        return None
    return float((rankdata(p)[positive].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def compare(rows, features_only=False):
    seeds = [q[0] for q in rows]
    y = np.asarray([q[1] for q in rows], dtype=float)
    report = dict(
        n=len(rows),
        positive=int(y.sum()),
        seeds=len(set(seeds)),
        positive_seeds=len({s for s, v, _ in rows if v}),
        negative_seeds=len({s for s, v, _ in rows if not v}),
    )
    if (
        min(y.sum(), len(y) - y.sum()) < 20
        or min(report["positive_seeds"], report["negative_seeds"]) < FOLDS
        or features_only
    ):
        return report
    group = folds(seeds)
    if any(len(np.unique(y[group != f])) < 2 for f in range(FOLDS)):
        return report
    scores = {}
    effects = {}
    losses = {}
    for key in rows[0][2]:
        pred = oof([r[2][key] for r in rows], y, group)
        losses[key] = (pred - y) ** 2
        scores[key] = dict(
            auc=auc(y, pred),
            brier=float(losses[key].mean()),
            average_prediction=float(pred.mean()),
            dimensions=len(rows[0][2][key]),
        )
    for a, b in zip(list(scores), list(scores)[1:]):
        effects[b + "_vs_" + a] = cluster_mean(seeds, losses[a] - losses[b])
    report.update(metrics=scores, brier_reduction=effects)
    return report


def examine(rows):
    samples = {k: [] for k in WINDOWS}
    alive = {k: [] for k in WINDOWS}
    by_melon = []
    for row in rows:
        for q in row["supports"]:
            if q["level"] != 9:
                continue
            basic = [q["turn"], q["mass"], q["pieces"]]
            # Retrospective supports use corrected centers, never passed to a policy.
            lower = [
                q["floor"],
                q["wall"],
                int(q["area"] == "corner"),
                q["under_n"],
                q["under_mass"],
            ]
            live_w = "W" in row["held"] and row["held"]["W"] > q["turn"]
            if row["gameover"]:
                by_melon.append(
                    (
                        row["seed"],
                        live_w,
                        dict(progress=basic, observed_lower=basic + lower),
                    )
                )
        if "W" not in row["eligible"]:
            continue
        entry = next(q for q in row["entries"] if "eligible/W" in q["starts"])
        if entry["drop"] != row["eligible"]["W"]:
            raise ValueError("different eligibility")
        data = features(entry)
        for q in labels(row):
            if q["origin"] == "eligible" and q["target"] == "W" and not q["immediate"]:
                if q["sustained"] is not None:
                    samples[q["horizon"]].append((row["seed"], q["sustained"], data))
                if q["alive"] is not None:
                    alive[q["horizon"]].append((row["seed"], q["alive"], data))
    return dict(
        watermelon_and_alive={str(k): compare(g) for k, g in samples.items()},
        alive={str(k): compare(g) for k, g in alive.items()},
        first_melon_then_live_w=compare(by_melon),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--panel", choices=("study", "corner", "motion"), default="study")
    args = ap.parse_args()
    src = args.folder / f"stage-{args.panel}-rows.json"
    rows = json.loads(src.read_bytes())
    report = examine(rows)
    write_json(
        args.folder / f"stage-values-{args.panel}.json",
        dict(
            usage="retrospective-only",
            sha256=digest(src),
            folds=FOLDS,
            penalty=PENALTY,
            **report,
        ),
    )
    for outcome, table in report.items():
        for key, v in (
            table.items()
            if outcome != "first_melon_then_live_w"
            else [("initial", table)]
        ):
            print(
                outcome,
                key,
                v["positive"],
                v["n"],
                {k: round(d["auc"], 4) for k, d in v.get("metrics", {}).items()},
            )
