"""Read-only validation screen. Checkpoint adoption is a separate deployment decision."""

import json
from collections import defaultdict

import numpy as np

from experiment_runtime.paths import confined, run_dir
from experiment_runtime.training_report import reconcile, verify_starts
from perception.data.schemas import digest

from .study_stats import compare_runs, mean, quantiles


def at_time(curve, seconds, latency_ms):
    """Last best *observed* eligible checkpoint. Never interpolate or extrapolate."""
    if not curve or any(
        a["wall_seconds"] > b["wall_seconds"] for a, b in zip(curve, curve[1:])
    ):
        raise ValueError("nonmonotone wall clock")
    ok = [
        q
        for q in curve
        if q["wall_seconds"] <= seconds
        and q.get("eligible_for_export")
        and q.get("val_score") is not None
        and q.get("val_p95_ms", float("inf")) < latency_ms
        and not any(q.get(k, 0) for k in ("errors", "invalid"))
    ]
    if not ok:
        return None
    best = max(ok, key=lambda row: row["val_score"])
    return {
        k: best.get(k)
        for k in (
            "epoch",
            "decisions",
            "wall_seconds",
            "val_score",
            "val_mean",
            "val_drops",
            "val_success_rate",
            "val_p95_ms",
        )
    }


def frontier(rows):
    """Preserve ties. Missing cost/quality dimensions cannot dominate a measured run."""
    axes = ("median", "drops", "samples_s", "negative_p95", "negative_rss")

    def dominates(a, b):
        return all(a[k] >= b[k] for k in axes) and any(a[k] > b[k] for k in axes)

    valid = [r for r in rows if all(r.get(k) is not None for k in axes)]
    return [row["id"] for row in valid if not any(dominates(v, row) for v in valid)]


def crossed(baseline, trial, rule, seed):
    # Each column is one shared game seed across all policies. Resample both
    # axes, preserving every pairing and dependence on shared evaluation games.
    if baseline.keys() != trial.keys():
        raise ValueError("unequal training seeds")
    keys = sorted(baseline)

    def inputs(runs, key):
        return np.asarray([[r[key] for r in runs[i]] for i in keys], dtype=np.float64)

    def delta(k):
        return float(np.mean(inputs(trial, k) - inputs(baseline, k)))

    x, y = inputs(baseline, "score"), inputs(trial, "score")
    if (
        x.ndim != 2
        or not x.size
        or y.shape != x.shape
        or not np.array_equal(inputs(baseline, "episode"), inputs(trial, "episode"))
    ):
        raise ValueError("unequal validation games")
    for i in keys:
        if [r["seed"] for r in baseline[i]] != [r["seed"] for r in trial[i]]:
            raise ValueError("unequal validation game seeds")
    n, m = x.shape
    gen = np.random.default_rng(seed)
    rows = gen.integers(n, size=(rule["bootstrap"], n, 1))
    cols = gen.integers(m, size=(rule["bootstrap"], 1, m))
    a, b = x[rows, cols], y[rows, cols]
    p = (1 - rule["confidence"]) / 2
    ci = quantiles((b - a).mean((1, 2)), (p, 1 - p))
    md = quantiles((np.median(b, axis=2) - np.median(a, axis=2)).mean(1), (p, 1 - p))
    improvement = float(np.mean(np.median(y, axis=1) - np.median(x, axis=1)))
    gain = dict(
        mean=delta("score"),
        median=improvement,
        drops=delta("drops"),
        ticks=delta("ticks"),
        removals=delta("number_removed"),
        first_success=delta("first_cycle_success"),
    )
    if min(gain["removals"], gain["first_success"]) < 0 or (
        rule["require_survival"] and min(gain["drops"], gain["ticks"]) < 0
    ):
        status, reason = "hold", "survival or cycle regression"
    elif n < 3 or m < rule["monitor_min_episodes"]:
        status, reason = (
            "inconclusive",
            "requires three training seeds and matched validation games",
        )
    elif min(ci[0], md[0]) > 0 and improvement > rule["median_margin"] * float(
        np.median(x, axis=1).mean()
    ):
        status, reason = (
            "candidate",
            "paired improvement subject to independent safety and estimated-input gates",
        )
    elif max(ci[1], md[1]) < 0:
        status, reason = "rejected", "score regression"
    else:
        status, reason = "inconclusive", "practical tie or uncertain effect"
    return dict(
        training_seeds=keys,
        games_per_seed=m,
        mean_ci=ci,
        median_ci=md,
        delta=gain,
        decision=status,
        reason=reason,
        cycle_evidence=bool(inputs(trial, "number_removed").sum()),
    )


def select(db, ids):
    comparisons = compare_runs(db, ids, "val")
    curves = {}
    groups = defaultdict(dict)
    table = []
    for trial in comparisons:
        j = trial["run"]
        path = run_dir(j, db.root)
        artifacts = {a["kind"]: db.artifact(a["id"]) for a in db.artifacts(j)}

        def verified(kind):
            a = artifacts[kind]
            file = confined(path, a["path"])
            if digest(file) != a["hash"]:
                raise ValueError("changed study file")
            return file

        study = json.loads(verified("manifest").read_bytes())["resolved"]
        spec = study["experiment"]
        if spec["kind"] != "ppo" or spec["split"] != "val":
            raise ValueError("selection uses validation PPO trials only")
        result = json.loads(verified("result").read_bytes())["result"]
        rule = study["selection"]
        seed = trial["train_seed"]
        name = spec["id"]
        if seed in groups[name]:
            raise ValueError("duplicate training seed")
        scores = sorted(
            json.loads(verified("scores").read_bytes()), key=lambda r: r["episode"]
        )
        summary = trial["summary"]
        if (
            summary["complete_rate"] != 1
            or summary["illegal"]
            or summary["p95_ms"] >= rule["latency_ms"]
            or result["errors"]
            or result["search_calls"]
            or result["decisions"] != spec["budget"]
            or result["actor_sha256"] != digest(verified("actor"))
            or len(scores) != spec["val_games"]
        ):
            raise ValueError("ineligible trial " + j)
        groups[name][seed] = scores
        curve = [
            json.loads(line) for line in verified("metrics").read_text().splitlines()
        ]
        tails, _ = verify_starts(
            study,
            json.loads(verified("censored").read_bytes()),
            json.loads(verified("curriculum").read_bytes())
            if "curriculum" in artifacts
            else None,
        )
        reconcile(
            curve,
            result,
            [json.loads(line) for line in verified("cycles").read_text().splitlines()],
            tails,
            study["env"],
        )
        curves[j] = curve
        rss = db.db.execute(
            """select max(json_extract(body,'$.metrics.max_rss.value')) from events
                    where job=? and kind='progress'""",
            (j,),
        ).fetchone()[0]
        table.append(
            dict(
                id=j,
                variant=name,
                train_seed=seed,
                decisions=spec["budget"],
                median=summary["median_score"],
                mean=summary["mean_score"],
                drops=summary["mean_drops"],
                per_drop=summary["score_per_drop"],
                double=summary["double_removals"],
                top=summary["top_rate"],
                samples_s=result["samples_s"],
                p95=summary["p95_ms"],
                peak_rss=rss,
                wall_seconds=curve[-1]["wall_seconds"],
                selected_epoch=result["validation"]["epoch"],
                final_median=result["final_validation"]["median_score"],
            )
        )
    seconds = min(q["wall_seconds"] for q in table)
    for q in table:
        q["by_wall"] = at_time(curves[q["id"]], seconds, rule["latency_ms"])
    base = table[0]["variant"]
    ranking = []
    for name, runs in groups.items():
        rows = [q for q in table if q["variant"] == name]
        report = dict(
            id=name,
            seeds=sorted(runs),
            budget=rows[0]["decisions"],
            median=mean([q["median"] for q in rows]),
            mean=mean([q["mean"] for q in rows]),
            drops=mean([q["drops"] for q in rows]),
            samples_s=mean([q["samples_s"] for q in rows]),
            seed_sd=float(np.std([q["median"] for q in rows], ddof=1))
            if len(rows) > 1
            else None,
            negative_p95=-mean([q["p95"] for q in rows]),
            negative_rss=-max(q["peak_rss"] for q in rows)
            if all(q.get("peak_rss") for q in rows)
            else None,
            wall_median=mean([q["by_wall"]["val_score"] for q in rows])
            if all(q["by_wall"] for q in rows)
            else None,
        )
        if name != base:
            report.update(crossed(groups[base], runs, rule, study["seeds"]["audit"]))
        ranking.append(report)
    return dict(
        baseline=base,
        wall_seconds=seconds,
        pareto=frontier(ranking),
        variants=ranking,
        trials=table,
    )
