"""Auditable, fixed-seed comparisons submitted through the same controller."""

import json
import math

import numpy as np

from experiment_runtime.paths import confined, run_dir
from experiment_runtime.store import Store
from perception.data.schemas import digest, write_json

from .metrics import paired
from .state import seed_for

LABEL = {
    "ppo": "R2",
    "imitation": "R3",
    "ppo-teacher": "R4",
    "ppo-noise": "sensor-tuned",
}
FIELDS = (
    "score_mean",
    "score_median",
    "score_std",
    "score_p10",
    "score_p90",
    "terminal",
    "truncated",
    "illegal",
    "errors",
    "invalid_paths",
    "decision_p50_ms",
    "decision_p95_ms",
    "simulations",
    "mcts_calls",
    "decisions",
    "max_tier_rate",
    "episode_length_mean",
    "search_ticks",
    "physics_ticks",
    "observation",
    "mask",
    "action_mode",
    "agent",
    "budget",
    "width",
)


def verified(db, j, kind):
    if db.job(j)["state"] != "succeeded":
        raise ValueError("unfinished input")
    records = [v for v in db.artifacts(j) if v["kind"] == kind]
    if len(records) != 1:
        raise ValueError("expected a single " + kind)
    a = db.artifact(records[0]["id"])
    p = confined(run_dir(j, db.root), a["path"])
    if (
        a["bytes"] > (12 if kind == "web-batch" else 4) * 1024**2
        or p.stat().st_size != a["bytes"]
        or digest(p) != a["hash"]
    ):
        raise ValueError("comparison input changed")
    return json.loads(p.read_bytes()), a["hash"]


def training(db, aid):
    if not aid:
        return {}
    a = db.artifact(aid)
    if a["kind"] not in ("actor", "search-model", "policy-bundle"):
        raise ValueError("model type")
    j = a["job"]
    req = db.request(j)
    if a["kind"] == "policy-bundle":
        return training(db, req.checkpoint_id) | dict(bundle=aid)
    report, _ = verified(db, j, "result")
    outcome = report["result"]
    algorithm = outcome.get("algorithm")
    if algorithm not in LABEL:
        raise ValueError("unexpected algorithm")
    if a["kind"] == "actor" and a["hash"] != outcome["actor_sha256"]:
        raise ValueError("actor identity")
    return dict(
        algorithm=algorithm,
        training_seed=req.seed,
        model=aid,
        model_sha256=a["hash"],
        source=req.config_id,
        training_job=j,
        training_s=outcome["seconds"],
        training_decisions=outcome.get("decisions", outcome.get("train_decisions")),
        training_examples=outcome.get("examples"),
        training_steps=outcome.get("step"),
        initial=req.checkpoint_id,
        params=outcome["params"],
    )


def read_case(db, j, suite):
    req = db.request(j)
    if req.job_type not in (
        "mcts_benchmark",
        "rl_eval",
        "expert_iteration",
        "policy_closed_loop_eval",
    ):
        raise ValueError("not a gameplay evaluation")
    report, result_hash = verified(db, j, "result")
    scores, score_hash = verified(db, j, "scores")
    result = report["result"]
    if (
        report["job_id"] != j
        or report["commit"] != req.git_commit
        or result.get("suite", "validation") != suite
        or req.seed != 28131
        or result.get("episodes") != 100
        or len(scores) != 100
        or {s["seed"] for s in scores}
        != {seed_for("game", suite, 28131, i) for i in range(100)}
    ):
        raise ValueError("mismatched gameplay cohort")
    good = [s["score"] for s in scores if s["terminal"] and not s["error"]]
    if len(good) != result["terminal"] or (
        good and not math.isclose(float(np.mean(good)), result["score_mean"])
    ):
        raise ValueError("inconsistent score artifact")
    model = training(db, req.checkpoint_id)
    if (
        req.job_type == "rl_eval"
        and req.config_id.startswith("web-random-")
        and not model
        and result.get("agent") == "random"
    ):
        group = "R0"
    elif req.job_type == "rl_eval":
        if model["model_sha256"] != result["actor_sha256"]:
            raise ValueError("model mismatch")
        group = LABEL[model["algorithm"]]
    elif req.job_type == "mcts_benchmark":
        group = "R1" if result["agent"] == "mcts" else "R0"
    elif req.job_type == "expert_iteration":
        group = "neural search"
    else:
        group = "RGB"
    case = dict(
        job=j,
        config=req.config_id,
        group=group,
        suite=suite,
        seeds=len(scores),
        git=req.git_commit,
        result_hash=result_hash,
        scores_hash=score_hash,
        profile=req.profile_id,
        eval_s=report["elapsed"],
        **model,
    )
    case.update({k: result[k] for k in FIELDS if k in result})
    return case, scores


def eligible(r, ms):
    return bool(
        r["terminal"] == 100
        and r["errors"] == 0
        and r.get("illegal", 0) == 0
        and r["truncated"] == 0
        and r.get("invalid_paths", 0) == 0
        and (r.get("decision_p95_ms") or math.inf) <= ms
    )


def decision(cases, mode):
    if not 2 <= len(cases) <= 8:
        raise ValueError("expected two to eight evaluations")
    first = cases[0]
    if mode == "describe":
        return None, "comparison only"
    if mode == "search":
        if (
            first["config"] != "validate-mcts"
            or any(
                r["suite"] != "validation"
                or r.get("budget") != 16
                or r.get("width") != 8
                or r["simulations"] != 16 * r["decisions"]
                or r["profile"] != first["profile"]
                for r in cases
            )
            or any(r["group"] != "neural search" for r in cases[1:])
        ):
            raise ValueError("search promotion inputs")
        if not eligible(first, 150.0):
            return None, "invalid incumbent"
        candidates = [
            r
            for r in cases[1:]
            if eligible(r, 150.0)
            and r["paired"]["pairs"] == 100
            and r["paired"]["ci95"][0] > 0
            and r["score_median"] >= first["score_median"]
        ]
        if not candidates:
            return first, "keep pure UCT"
    elif mode == "policy":
        if any(
            r["suite"] != "promotion"
            or r["config"] != "actor-promotion-observable"
            or r.get("mcts_calls") != 0
            or r.get("mask") != "observable"
            or r.get("action_mode") != "argmax"
            or r["profile"] != first["profile"]
            for r in cases
        ):
            raise ValueError("policy promotion requires independent observable actors")
        if len({r["model_sha256"] for r in cases}) != len(cases):
            raise ValueError("duplicate model")
        candidates = [r for r in cases if eligible(r, 40.0)]
        if not candidates:
            return None, "no eligible policy"
    else:
        raise ValueError("promotion mode")
    winner = max(
        candidates,
        key=lambda r: (r["score_mean"], r["score_median"], -r["decision_p95_ms"]),
    )
    return winner, "passes " + mode + " gate"


def compare(c):
    db = Store(readonly=True)
    mode = c.options["comparison"]
    suite = c.options.get("suite", "promotion" if mode == "policy" else "validation")
    reference = None
    cases = []
    try:
        runs = c.req.depends_on
        if mode == "search":
            runs = sorted(
                runs, key=lambda j: db.request(j).config_id != "validate-mcts"
            )
        for i, j in enumerate(runs):
            if c.stopping():
                raise InterruptedError
            case, scores = read_case(db, j, suite)

            if case["profile"] != c.req.profile_id and c.req.profile_id == "classic512":
                raise ValueError("web comparison profile mismatch")
            if reference is None:
                reference = scores
            case["paired"] = paired(scores, reference)
            cases.append(case)
            c.progress("comparison", i + 1, len(c.req.depends_on), "runs")
    finally:
        db.db.close()
    winner, reason = decision(cases, mode)
    outcome = dict(
        selection=mode,
        promotion_reason=reason,
        winner=winner["job"] if winner else None,
        candidates=len(cases),
        suite=suite,
        seed_count=100,
    )
    if winner:
        outcome.update(
            selected_model=winner.get("model"), selected_score=winner["score_mean"]
        )
    write_json(
        c.path / "comparison.json",
        dict(format="paired-v1", reference=cases[0]["job"], rows=cases, result=outcome),
    )
    c.output("comparison-table", "comparison.json", True)
    return outcome
