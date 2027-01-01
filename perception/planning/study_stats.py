"""One row per game, including right-censoring. Never resample frames as games."""

import itertools
import json
from collections import Counter

import numpy as np

from experiment_runtime.paths import run_dir
from perception.data.schemas import digest


def quantiles(values, ps=(0.25, 0.5, 0.75)):
    return (
        [float(x) for x in np.quantile(values, ps)] if len(values) else [None] * len(ps)
    )


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def summarize(rows, elapsed, split):
    n = len(rows)
    if not n:
        raise ValueError("empty evaluation")
    reasons = Counter(x["termination_reason"] for x in rows)
    valid = [
        x
        for x in rows
        if x["termination_reason"]
        in ("gameover", "drop_limit", "tick_limit", "decision_limit")
    ]
    finished = [x for x in valid if x["termination_reason"] == "gameover"]
    scores = [x["score"] for x in valid]
    q1, med, q3 = quantiles(scores)
    ticks = sum(x["ticks"] for x in rows)
    decisions = sum(x["decisions"] for x in rows)
    drops = sum(x["drops"] for x in rows)
    sims = sum(x.get("simulations", 0) for x in rows)
    cycles = list(itertools.chain.from_iterable(x["cycles"] for x in rows))
    won = [x for x in cycles if x["status"] == "success"]
    lost = [x for x in cycles if x["status"] == "gameover"]
    latency = list(itertools.chain.from_iterable(x["latency_ms"] for x in rows))
    p50, p95, p99 = quantiles(latency, (0.50, 0.95, 0.99))
    durations = list(itertools.chain.from_iterable(x["durations"] for x in rows))
    d50, d95, d99 = quantiles(durations, (0.50, 0.95, 0.99))
    repeats = sum(x["number_removed"] >= 2 for x in rows)
    successes = sum(x["number_removed"] >= 1 for x in rows)
    scored_drops = sum(x["drops"] for x in valid)
    return dict(
        split=split,
        n=n,
        scored_n=len(valid),
        natural_n=len(finished),
        mean_final_score=mean([x["score"] for x in finished]),
        mean_score=mean(scores),
        median_score=med,
        score_q1=q1,
        score_q3=q3,
        score_iqr=q3 - q1 if scores else None,
        max_score=max(scores, default=None),
        score_per_drop=sum(scores) / scored_drops if scored_drops else None,
        reasons=dict(reasons),
        complete_rate=len(valid) / n,
        gameover_rate=len(finished) / n,
        failure_rate=1 - len(valid) / n,
        illegal=sum(x["illegal"] for x in rows),
        mean_drops=mean([x["drops"] for x in valid]),
        mean_ticks=mean([x["ticks"] for x in valid]),
        max_tier=max(x["max_tier"] for x in rows),
        top_rate=sum(x["watermelon"] for x in rows) / n,
        success_rate=successes / n,
        repeat_rate=repeats / n,
        conditional_repeat_rate=repeats / successes if successes else None,
        double_removals=len(won),
        removals_per_1000=1000 * len(won) / drops if drops else None,
        max_streak=max(x["number_removed"] for x in rows),
        failed_cycles=len(lost),
        censored_cycles=len(cycles) - len(won) - len(lost),
        successful_cycle_quartiles={
            k: quantiles([c[k] for c in won]) for k in ("drops", "ticks", "decisions")
        },
        failed_cycle_quartiles={
            k: quantiles([c[k] for c in lost]) for k in ("drops", "ticks", "decisions")
        },
        residual={
            k: mean([c["residual"][k] for c in won])
            for k in ("height", "occupancy", "open_width", "clearance")
        },
        no_cycle_reason=None if won else "No completed cycle in observed exposure",
        mean_first_height=mean(
            [
                c["first_watermelon"][1]
                for c in cycles
                if c["first_watermelon"] is not None
            ]
        ),
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        median_duration_ticks=d50,
        p95_ticks=d95,
        p99_ticks=d99,
        decisions=decisions,
        ticks=ticks,
        drops=drops,
        waits=decisions - drops,
        simulations=sims,
        wait_ticks_hist=dict(Counter(str(t) for x in rows for t in x["waits"])),
        decisions_s=decisions / elapsed,
        physics_ticks_s=ticks / elapsed,
        drops_s=drops / elapsed,
        simulations_s=sims / elapsed if sims else None,
        mean_depth=mean(
            [x["mean_depth"] for x in rows if x.get("mean_depth") is not None]
        ),
        elapsed_s=elapsed,
    )


def paired(baseline, other, rule, seed):
    def index(rows):
        out = {x["seed"]: x for x in rows}
        if len(out) != len(rows):
            raise ValueError("duplicate game")
        return out

    a, b = map(index, (baseline, other))
    if not a or a.keys() != b.keys():
        raise ValueError("unmatched episode seeds")
    complete = [
        k
        for k in a
        if all(
            t[k]["termination_reason"]
            in ("gameover", "decision_limit", "drop_limit", "tick_limit")
            and not t[k]["illegal"]
            for t in [a, b]
        )
    ]
    if not complete:
        return dict(
            n=0, excluded=len(a), decision="inconclusive", reason="no complete pairs"
        )
    x, y = (np.array([t[k]["score"] for k in complete], dtype=float) for t in (a, b))
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(x), size=(rule["bootstrap"], len(x)))
    alpha = (1 - rule["confidence"]) / 2
    delta = y - x
    ci = quantiles(delta[samples].mean(1), (alpha, 1 - alpha))
    md_ci = quantiles(
        np.median(y[samples], axis=1) - np.median(x[samples], axis=1),
        (alpha, 1 - alpha),
    )
    progress = {
        k: mean([b[i][k] - a[i][k] for i in complete])
        for k in ("ticks", "drops", "number_removed", "runtime_s")
    }
    improvement = float(np.median(y) - np.median(x))
    if len(complete) != len(a) or len(x) < rule["monitor_min_episodes"]:
        result, reason = "inconclusive", "incomplete or small sample"
    elif (
        rule["require_survival"] and (progress["drops"] < 0 or progress["ticks"] < 0)
    ) or progress["number_removed"] < 0:
        result, reason = "hold", "survival or cycle regression"
    elif (
        improvement > rule["median_margin"] * np.median(x)
        and ci[0] > 0
        and md_ci[0] > 0
    ):
        result, reason = (
            "candidate",
            "positive paired CIs and practical improvement, separate safety and replication gates remain",
        )
    elif ci[1] < 0 and md_ci[1] < 0:
        result, reason = "rejected", "paired score regression"
    else:
        result, reason = "inconclusive", "practical tie or uncertain paired effect"
    return dict(
        n=len(x),
        excluded=len(a) - len(x),
        mean_diff=mean(delta),
        median_diff=improvement,
        median_paired_diff=float(np.median(delta)),
        ci_mean=ci,
        ci_median=md_ci,
        change=progress,
        decision=result,
        reason=reason,
    )


def sensitivity_key(m, index):
    """Match the same frozen actor and evaluator, changing only sensor noise."""
    s = m["resolved"]
    e = s["experiment"]
    mode = s["model"]["observation"]
    inputs = m["inputs"]
    if (
        e["kind"] != "actor"
        or e["split"] != "val"
        or inputs.get("checkpoint", {}).get("kind") != "actor"
        or mode != ("oracle", "noisy_oracle")[index]
        or (index == 0 and "dataset" in inputs)
        or (index == 1 and inputs.get("dataset", {}).get("kind") != "noise-profile")
    ):
        raise ValueError("expected clean then perturbed validation of one actor")
    settings = {k: v for k, v in e.items() if k not in ("id", "changes")}
    return (
        inputs["checkpoint"],
        m["git"],
        m["lock_sha256"],
        m["request"]["limits"],
        m["request"]["seed"],
        s | dict(experiment=settings, model=s["model"] | {"observation": "paired"}),
    )


def compare_runs(db, ids, split, *, sensitivity=False):
    if sensitivity and (len(ids) != 2 or split != "val"):
        raise ValueError("sensitivity needs two validation runs")
    if not 2 <= len(ids) <= 32 or len(ids) != len(set(ids)):
        raise ValueError("choose distinct completed runs")
    rows = []
    reference = None
    initial = {}
    output = []
    for j in ids:
        if db.job(j)["state"] != "succeeded":
            raise ValueError("unfinished trial")
        path = run_dir(j, db.root)
        hashes = {db.artifact(a["id"])["path"]: a["hash"] for a in db.artifacts(j)}

        def load(name):
            file = path / name
            if digest(file) != hashes.get(name):
                raise ValueError("unsealed input")
            return json.loads(file.read_bytes())

        m = load("manifest.json")
        study = m["resolved"]
        if study["experiment"]["split"] != split:
            raise ValueError("wrong split")
        env = study["env"]
        e = study["experiment"]
        if e["kind"] not in ("ppo", "search", "actor"):
            raise ValueError("not a game evaluation")
        if e.get("initialization") == "ppo":
            source = m["inputs"]["checkpoint"]["hash"]
            if initial.setdefault(m["request"]["seed"], source) != source:
                raise ValueError("incomparable PPO parent checkpoints")
        evaluation_mode = e.get("validation_observation", study["model"]["observation"])
        conditions = [
            e["stage"],
            e.get("initialization"),
            e.get("budget"),
            e.get("val_games", e.get("n")),
            sensitivity_key(m, len(rows)) if sensitivity else evaluation_mode,
            m["inputs"]["dataset"]["hash"]
            if not sensitivity and evaluation_mode == "noisy_oracle"
            else None,
            m["environment_sha256"],
            study["seeds"][split],
            study["selection"],
            *[
                env[k]
                for k in (
                    "max_drops",
                    "decision_limit_eval",
                    "tick_limit_eval",
                    "max_time_per_episode_s",
                    "eval_budget",
                )
            ],
        ]
        if reference is not None and conditions != reference:
            raise ValueError("incomparable evaluation limits")
        reference = conditions
        r = load("scores.json")
        if any(x["split"] != split for x in r):
            raise ValueError("score split mismatch")
        if sensitivity and (
            len(r) != e["n"]
            or any(x["model_version"] != m["inputs"]["checkpoint"]["id"] for x in r)
        ):
            raise ValueError("incomplete or inconsistent actor validation")
        rows.append(r)
        origin = (
            m["inputs"]["checkpoint"]["job"]
            if e["kind"] == "actor"
            else j
            if e["kind"] == "ppo"
            else None
        )
        item = dict(
            run=j,
            training_run=origin,
            cohort_seed=study["seeds"][split],
            experiment=study["experiment"]["id"],
            train_seed=db.request(origin).seed if origin is not None else None,
            summary=summarize(r, max(sum(x["runtime_s"] for x in r), 1e-9), split),
        )
        if sensitivity:
            item.update(
                observation=evaluation_mode,
                actor=m["inputs"]["checkpoint"]["id"],
                noise_sha256=m["inputs"].get("dataset", {}).get("hash"),
            )
        if len(rows) > 1:
            item["paired"] = paired(
                rows[0], r, study["selection"], study["seeds"]["audit"]
            )
            if sensitivity:
                item["paired"].update(
                    decision="diagnostic", reason="matched sensor sensitivity only"
                )
            elif split != "val":
                item["paired"].update(
                    decision="frozen", reason="no post-selection tuning"
                )
        output.append(item)
    return output
