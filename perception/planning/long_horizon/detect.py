"""Prospective, fixed-panel detection. Synthetic fixtures never enter a live analysis."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from experiment_runtime.contracts import digest_obj

from .statistics import describe, paired_games


@dataclass(frozen=True)
class Point:
    run: str
    epoch: int
    steps: int
    panel: tuple
    contract: str
    scores: tuple
    first: tuple
    valid: bool = True

    @property
    def median(self):
        return float(np.median(self.scores))

    @property
    def mean(self):
        return float(np.mean(self.scores))

    @property
    def rate(self):
        return float(np.mean(self.first))

    @property
    def tail(self):
        return float(np.quantile(self.scores, 0.9))


def make_point(run, epoch, steps, games, contract):
    rows = sorted(games, key=lambda r: r["seed"])
    seeds = tuple(r["seed"] for r in rows)
    if len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("invalid fixed panel")
    return Point(
        run,
        epoch,
        steps,
        seeds,
        contract,
        tuple(r["score"] for r in rows),
        tuple(int(r["number_removed"] > 0) for r in rows),
        all(
            r["termination_reason"]
            in ("gameover", "drop_limit", "decision_limit", "tick_limit")
            and r["illegal"] == 0
            and np.isfinite(r["score"])
            for r in rows
        ),
    )


def plateau(points, p, draws=1000):
    """Theil-Sen slope per 100k decisions. Resample trajectories of fixed evaluation seeds."""
    rule = p["plateau"]
    if len(points) != rule["count"] or not all(q.valid for q in points):
        raise ValueError("incomplete window")
    if len({(q.contract, q.panel) for q in points}) != 1:
        raise ValueError("incompatible panels")
    x = np.array([q.steps for q in points])
    if np.any(np.diff(x) <= 0):
        raise ValueError("non-increasing checkpoint")
    y = np.asarray([q.scores for q in points], float)
    rng = np.random.default_rng(287711)
    ids = rng.integers(y.shape[1], size=(draws + 1, y.shape[1]))
    ids[0] = np.arange(y.shape[1])
    sampled = y[:, ids]
    i, j = np.array(list(combinations(range(len(x)), 2))).T
    slopes = {}
    status = "flat"
    for key, v in (("median", np.median(sampled, 2)), ("mean", sampled.mean(2))):
        s = np.median((v[j] - v[i]) / (x[j] - x[i])[:, None], axis=0) * 100000
        den = np.maximum(np.abs(np.median(v, axis=0)), rule["epsilon"])
        slope = s / den
        alpha = 1 - rule["support"]
        ci = np.quantile(slope[1:], [alpha / 2, 1 - alpha / 2])
        threshold = rule["absolute_slope_per_100k"]
        slopes[key] = dict(slope=float(slope[0]), absolute=float(s[0]), ci=ci.tolist())
        if abs(slope[0]) >= threshold:
            status = "changing" if not ci[0] <= 0 <= ci[1] else "uncertain"
        elif max(abs(ci)) >= threshold and status == "flat":
            status = "uncertain"
    medians = [q.median for q in points]
    target = float(np.median(medians))
    # Break medoid ties by the latest preceding checkpoint.
    ref = min(points, key=lambda q: (abs(q.median - target), -q.steps))
    return dict(
        status=status,
        pre=[q.epoch for q in points],
        reference=ref.epoch,
        end=points[-1].epoch,
        last_step=points[-1].steps,
        median=target,
        mean=float(np.mean([q.mean for q in points])),
        clear=float(np.mean([q.rate for q in points])),
        p90=float(np.median([q.tail for q in points])),
        slopes=slopes,
    )


def detect(points, p, *, schedule=None):
    """Scan in time order. A gap starts a new window and invalidates pending persistence."""
    rule = p["transition"]
    required = rule["sustained"]
    k = p["plateau"]["count"]
    eps = p["plateau"]["epsilon"]
    report = []
    history = []
    baseline = None
    pending = None
    expected = {epoch: i for i, epoch in enumerate(schedule or ())}
    if len({q.epoch for q in points}) != len(points):
        raise ValueError("duplicate checkpoint")
    for point in points:
        previous = history[-1] if history else None
        gap = previous is not None and (
            previous.panel != point.panel
            or previous.contract != point.contract
            or point.steps <= previous.steps
            or point.epoch <= previous.epoch
            or (
                schedule is not None
                and expected.get(point.epoch, -1)
                != expected.get(previous.epoch, -3) + 1
            )
        )
        if (
            not point.valid
            or gap
            or schedule is not None
            and point.epoch not in expected
        ):
            if pending:
                pending.update(status="uncertain", reason="gap_or_protocol_change")
            report.append(
                dict(status="interrupted", epoch=point.epoch, reason="invalid_or_gap")
            )
            history = []
            baseline = pending = None
            if not point.valid or (
                schedule is not None and point.epoch not in expected
            ):
                continue
        if baseline:
            growth = (point.median - baseline["median"]) / max(
                eps, abs(baseline["median"])
            )
            score = growth >= rule["jump_median"]
            cycle = (
                point.rate - baseline["clear"] >= rule["jump_clear"]
                and point.mean >= baseline["mean"]
            )
            rising = point.tail > baseline["p90"] * (1 + rule["jump_median"])
            if pending:
                kept = score if pending["signal"] == "score" else cycle
                if kept:
                    pending["persistence"] += 1
                    pending["through"] = point.epoch
                    if pending["persistence"] >= required:
                        pending.update(status="needs_fresh", confirmation=point.epoch)
                        pending = baseline = None
                        history = []
                else:
                    pending.update(
                        status="rejected", reason="transient", through=point.epoch
                    )
                    pending = None
            elif score or cycle:
                duration = (point.steps - baseline["last_step"]) / p["decision_batch"]
                slope = growth * 100000 / (point.steps - baseline["last_step"])
                sudden = duration <= rule["maximum_rise_epochs"] and (
                    cycle
                    or slope
                    > abs(baseline["slopes"]["median"]["slope"])
                    + p["plateau"]["absolute_slope_per_100k"]
                )
                event = dict(
                    status="candidate" if sudden else "gradual",
                    epoch=point.epoch,
                    interval=[previous.steps, point.steps],
                    signal="score" if score else "cycle",
                    baseline=baseline,
                    persistence=1,
                    growth=growth,
                    through=point.epoch,
                )
                report.append(event)
                if sudden:
                    pending = event
                else:
                    baseline = None
                    history = []
            elif rising:
                report.append(
                    dict(status="leading_signal", epoch=point.epoch, baseline=baseline)
                )
        history.append(point)
        if len(history) >= k and not pending:
            window = plateau(history[-k:], p)
            if window["status"] == "flat":
                baseline = window
                report.append(
                    dict(status="plateau", epoch=point.epoch, baseline=window)
                )
            elif baseline is None:
                report.append(
                    dict(status=window["status"], epoch=point.epoch, window=window)
                )
        if len(history) > k:
            history = history[-k:]
    return [q | dict(run=points[0].run, rule=p["version"]) for q in report]


def confirm(event, baseline, candidate, p, *, ordinal, used=()):
    """Bonferroni alpha allocation for the predeclared per-arm cap plus an unadjusted 95% CI."""
    rule = p["transition"]
    if (
        event["status"] != "needs_fresh"
        or event["persistence"] < rule["sustained"]
        or not 0 <= ordinal < rule["confirmations_per_arm"]
    ):
        raise ValueError("ineligible confirmation")
    seeds = {r["seed"] for r in baseline}
    if len(seeds) < 50 or seeds.intersection(used):
        raise ValueError("not a fresh panel")
    a, b = describe(baseline), describe(candidate)
    test = paired_games({0: baseline}, {0: candidate})
    adjusted = paired_games(
        {0: baseline},
        {0: candidate},
        alpha=rule["family_alpha"] / rule["confirmations_per_arm"],
    )
    clean = not (a["failures"] or b["failures"] or a["illegal"] or b["illegal"])
    status = (
        "confirmed"
        if clean and adjusted["ci"][0] > 0
        else "rejected"
        if clean and test["ci"][1] <= 0
        else "uncertain"
    )
    return event | dict(
        status=status,
        ordinal=ordinal,
        fresh_panel=digest_obj(sorted(seeds)),
        paired=test,
        adjusted_ci=adjusted["ci"],
        median_delta=b["median"] - a["median"],
        clear_delta=b["first"] - a["first"],
        survival_delta=b["mean_drops"] - a["mean_drops"],
        reason="passed_adjusted_lower_bound"
        if status == "confirmed"
        else "fresh_evaluation_failure"
        if not clean
        else "insufficient_fresh_support",
    )


def gate(p, points, diagnostics, *, events=(), resource_blocked=False, fresh=None):
    rule = p["gates"]
    if resource_blocked:
        return "resource_blocked"
    n = rule["unstable_epochs"]
    if any(
        not np.isfinite([m["kl"], m["loss"], m["grad_norm"]]).all() for m in diagnostics
    ) or (
        len(diagnostics) >= n
        and all(m["kl"] > rule["unstable_kl"] for m in diagnostics[-n:])
    ):
        return "unstable"
    if any(q["status"] == "confirmed" for q in events):
        return "confirmed"
    if any(q["status"] in ("candidate", "needs_fresh") for q in events):
        return "breakthrough_candidate"
    if len(points) < 2 or not all(q.valid for q in points[-2:]):
        return "plateau_uncertain"
    x, y = points[-2:]
    if y.contract != x.contract or y.panel != x.panel:
        return "plateau_uncertain"
    if (
        y.median > x.median + rule["meaningful_score"] * max(1, x.median)
        and y.mean > x.mean
    ):
        return "learning"
    if y.rate - x.rate >= rule["meaningful_clear"] or y.tail > 1.10 * x.tail:
        return "emerging"
    stages = [q for q in points if q.epoch in p["stage_epochs"] and q.valid]
    k = rule["stagnation_stages"]
    if (
        len(stages) > k
        and fresh
        and fresh["upper_relative"] < rule["meaningful_score"]
        and all(
            b.median < a.median + rule["meaningful_score"] * max(1, a.median)
            and b.rate - a.rate < rule["meaningful_clear"]
            for a, b in zip(stages[-k - 1 : -1], stages[-k:], strict=True)
        )
    ):
        return "stagnant"
    return "plateau_uncertain"
