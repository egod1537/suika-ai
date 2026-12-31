"""GT matching, masked targets and error accounting. Never imported by the motion head."""

import math
from collections import Counter, defaultdict

import numpy as np

from ..inference.motion import FIELDS
from .metrics import match, ratio


def available(o):
    base = bool(o["regression_valid"])
    return [
        base,
        base,
        o["angle_visible"],
        o["angular_valid"],
        o["linear_valid"],
        o["linear_valid"],
        o["angular_valid"],
    ]


def targets(o, settings):
    scales = settings["scales"]
    y = [
        (o[k] or 0.0) / s
        for k, s in zip(("vx", "vy", "omega", "ax", "ay", "alpha"), scales, strict=True)
    ]
    return o["angle"], y, available(o)


def error(k, v, t):
    return math.atan2(math.sin(v - t), math.cos(v - t)) if k == "theta" else v - t


def distribution(values):
    a = np.array(values, dtype=float)
    if not len(a):
        return dict(n=0, p50=None, p95=None, p99=None)
    if not np.isfinite(a).all():
        raise FloatingPointError("invalid measurement")
    return dict(
        n=len(a),
        p50=float(np.median(a)),
        p95=float(np.quantile(a, 0.95)),
        p99=float(np.quantile(a, 0.99)),
    )


def slice_names(o, m, p):
    x, y, r = o["x"], o["y"], o["radius"]
    names = ["all"]
    if r / p.width <= 0.05:
        names.append("small")
    if o["type_id"] >= len(p.type_ids) - 3:
        names.append("high_tier")
    if min(x, p.width - x) <= 1.12 * r:
        names.append("wall")
    if o["visible_fraction"] < 0.9:
        names.append("cropped")
    if o["collision"]:
        names.append("collision")
    if o["new_object"]:
        names.append("new_or_reset")
    if abs(o["vx"]) + abs(o["vy"]) < 0.1:
        names.append("stationary")
    if o["vy"] <= -2:
        names.append("fast_fall")
    for key in ("pre_merge", "post_merge", "near_terminal"):
        if m["provenance"].get(key):
            names.append(key)
    if m.get("double_event"):
        names.append("double")
    return names


def score_errors(values, denominator):
    if not values:
        return dict(n=0, valid_gt=denominator, coverage=ratio(0, denominator), mae=None)
    residual, expected = np.array(values, dtype=float).T
    delta = np.abs(residual)
    return distribution(delta.tolist()) | dict(
        valid_gt=denominator,
        coverage=ratio(len(delta), denominator),
        mae=float(delta.mean()),
        rmse=float(np.sqrt(np.mean(residual**2))),
        bias=float(residual.mean()),
        zero_mae=float(np.abs(expected).mean()),
        zero_rmse=float(np.sqrt(np.mean(expected**2))),
        stationary_fp=ratio(
            int(((np.abs(expected) < 0.1) & (delta > 0.5)).sum()),
            int((np.abs(expected) < 0.1).sum()),
        ),
        nonzero_sign=ratio(
            int(
                (
                    (np.abs(expected) > 0.1)
                    & (np.sign(expected + residual) == np.sign(expected))
                ).sum()
            ),
            int((np.abs(expected) > 0.1).sum()),
        ),
    )


class MotionScores:
    def __init__(self, p):
        self.profile = p
        self.counts = Counter()
        self.denominator = Counter()
        self.rows = defaultdict(list)
        self.by_slice = defaultdict(list)
        self.direction = defaultdict(list)

    def add(self, m, obs, observed, common):
        gt = [o for o in m["objects"] if o["visible_fraction"] > 0]
        pred = obs["objects"]
        pairs = dict(match(gt, pred, 0.025, self.profile))
        self.counts.update(
            frames=1,
            objects=len(gt),
            matched=len(pairs),
            pred=len(pred),
            count_error=abs(len(gt) - len(pred)),
            common_windows=int(common),
        )
        records = []
        for i, o in enumerate(gt):
            strata = slice_names(o, m, self.profile)
            if common:
                strata.append("window8")
            ok = available(o)
            truth = {
                k: o["angle" if k == "theta" else k]
                for k, flag in zip(FIELDS, ok, strict=True)
                if flag
            }
            for group in strata:
                self.counts[group] += 1
                self.counts[group + "_hit"] += int(i in pairs)
                for k in truth:
                    self.denominator[group, k] += 1
            values = observed[pairs[i]].estimates if i in pairs else {}
            for method, prediction in values.items():
                for key in truth.keys() & prediction.keys():
                    t = truth[key]
                    v = float(prediction[key])
                    pair = error(key, v, t), t
                    self.rows[method, key].append(pair)
                    if "collision" in strata:
                        self.by_slice["collision", method, key].append(pair)
                    if common:
                        self.by_slice["window8", method, key].append(pair)
                if "vx" in truth and "vx" in prediction:
                    x, y = prediction["vx"], prediction["vy"]
                    a, b = truth["vx"], truth["vy"]
                    if math.hypot(a, b) > 0.1 and math.hypot(x, y) > 1.0e-7:
                        self.direction[method].append(
                            abs(math.atan2(a * y - b * x, a * x + b * y))
                            * 180.0
                            / math.pi
                        )
            records.append(
                dict(
                    id=o["entity_id"],
                    type=o["type_id"],
                    groups=strata,
                    gt=truth,
                    matched=i in pairs,
                    estimates=values,
                )
            )
        return records

    def report(self):
        counts = self.counts
        fields = {
            method: {
                k: score_errors(
                    self.rows.get((method, k), []), self.denominator["all", k]
                )
                for k in FIELDS
            }
            for method in sorted({m for m, _ in self.rows})
        }
        groups = (
            "all",
            "small",
            "high_tier",
            "wall",
            "cropped",
            "stationary",
            "fast_fall",
            "collision",
            "new_or_reset",
            "pre_merge",
            "post_merge",
            "near_terminal",
            "double",
            "window8",
        )
        return dict(
            fields=fields,
            coverage={
                k: dict(
                    n=counts[k],
                    matched=counts[k + "_hit"],
                    recall=ratio(counts[k + "_hit"], counts[k]),
                )
                for k in groups
            },
            common_windows=counts["common_windows"],
            count_mae=ratio(counts["count_error"], counts["frames"]),
            direction_deg={
                m: distribution(v) | dict(mae=float(np.mean(v)))
                for m, v in self.direction.items()
            },
            slices={
                g: {
                    method: {
                        k: score_errors(
                            self.by_slice.get((g, method, k), []),
                            self.denominator[g, k],
                        )
                        for k in FIELDS
                    }
                    for method in fields
                }
                for g in ("window8", "collision")
            },
        )


def episode_ci(rows, seed, draws):
    """Equal episode weights. Small validation sets remain explicitly inconclusive."""
    r = np.random.default_rng(seed)
    result = {}
    for key in sorted({k for row in rows for k in row if k != "episode"}):
        data = [row[key] for row in rows if row.get(key) is not None]
        if len(data) < 2:
            result[key] = dict(n=len(data), reason="too_few_episodes")
            continue
        means = r.choice(data, size=(draws, len(data))).mean(axis=1)
        result[key] = dict(
            n=len(data),
            mean=float(np.mean(data)),
            ci95=np.quantile(means, [0.025, 0.975]).tolist(),
            limited=len(data) < 10,
        )
    return result
