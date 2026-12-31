"""Read-only PPO accounting for the original and extended public action schemas."""

import json
import math
from collections import Counter

from perception.data.schemas import digest

from .paths import confined, run_dir
from .resource_report import checked
from .studies import fingerprint


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def score_window(rows):
    """Weight each completed trajectory equally, even across rollout boundaries."""
    count = total = 0
    for row in rows:
        n = row["episodes"]
        check(type(n) is int and n >= 0, "episode count")
        if n:
            score = row["score_mean"] * n
            # Older epochs contain the unrounded mean of integer scores.
            check(math.isclose(score, round(score), abs_tol=1e-6), "nonintegral scores")
            check(round(score) == row.get("score_sum", round(score)), "score total")
            total += round(score)
            count += n
    return dict(games=count, mean=round(total / count, 4) if count else None)


def summarize(rows, result, *, actions=512):
    check(len(rows) == result["epochs"] > 0, "incomplete log")
    check(
        actions in (512, 517)
        and result["action_bins"] == actions
        and result["search_calls"] == 0,
        "action contract",
    )
    hist = [0] * actions
    previous = steps = 0
    for i, row in enumerate(rows):
        check(row["epoch"] == i + 1 and row["policy_version"] == i, "epoch sequence")
        check(
            all(
                math.isfinite(row[k])
                for k in (
                    "loss",
                    "actor_loss",
                    "critic_loss",
                    "kl",
                    "entropy",
                    "grad_norm",
                )
            ),
            "nonfinite learning statistic",
        )
        counts = row["histogram"]
        check(
            len(counts) == actions and all(type(v) is int and v >= 0 for v in counts),
            "histogram",
        )
        check(
            sum(counts) + row["invalid"] == row["decisions"] - previous, "sample count"
        )
        check(
            math.isclose(row["noise_fraction"], 0) or result.get("noise_profile"),
            "unregistered noise",
        )
        previous = row["decisions"]
        steps += row["updates"]
        check(row["step"] == steps, "optimizer sequence")
        hist = [a + b for a, b in zip(hist, counts, strict=True)]
    all_scores = score_window(rows)
    check(all_scores["games"] == result["total_episodes"], "game count")
    check(
        previous == result["decisions"]
        and steps == result["total_updates"] == result["step"],
        "training counters",
    )
    check(sum(row["invalid"] for row in rows) == result["errors"], "physics errors")
    check(
        sum(row["physics_ticks"] for row in rows) == result["total_ticks"],
        "physics ticks",
    )
    check(0 < result["max_weight_delta"] < math.inf, "weight change")
    if "training_peak" in result:
        check(
            max((row["score_peak"] for row in rows if row["episodes"]), default=None)
            == result["training_peak"],
            "peak score",
        )
        check(
            sum(row["top_games"] for row in rows) == result["top_tier_games"],
            "tier count",
        )
        check(
            sum(row["score_sum"] for row in rows) == result["total_completed_score"],
            "completed score",
        )
    return dict(
        decisions=previous,
        updates=steps,
        errors=result["errors"],
        truncated=sum(row["truncated"] for row in rows),
        ticks=result["total_ticks"],
        bins_used=sum(x > 0 for x in hist[:512]),
        seconds=round(result["seconds"], 2),
        decisions_per_second=round(previous / result["seconds"], 2),
        all=all_scores,
        last_30=score_window(rows[-30:]),
        last_100=score_window(rows[-100:]),
        peak=result.get("training_peak"),
        top_games=result.get("top_tier_games"),
        monitor_best=result.get("best_val"),
        noise_end=rows[-1]["noise_fraction"],
    )


def verify_starts(study, partial, curriculum):
    """Resolve a missing C1 tail label only against a registered training start."""
    kind = study.get("model", {}).get("curriculum", "C0")
    check((kind in ("C1", "C2")) == (curriculum is not None), "curriculum identity")
    if curriculum is None:
        return partial, 0
    out = []
    matched = 0
    for c in partial:
        if c["cycle_id"] == 0 and (c["start_drop"] or c["start_tick"]):
            matches = [
                r["kind"]
                for r in curriculum["items"]
                if (r["seed"], r["tick"], r["turn"])
                == (c["seed"], c["start_tick"], c["start_drop"])
            ]
            check(
                len(matches) == 1 and matches[0] != "empty",
                "unknown or ambiguous training start",
            )
            if "start_kind" in c:
                check(c["start_kind"] == matches[0], "wrong training start")
            else:
                check(kind == "C1", "missing training start")
                c = c | dict(start_kind=matches[0])
                matched += 1
        out.append(c)
    return out, matched


def reconcile(rows, result, cycles, partial, env):
    """Check the three independent records of experience, including censored tails."""
    check(
        env["drop_positions"] == 512
        and env["hold_mode"] in ("fixed_drop", "drop_wait"),
        "invalid drop geometry",
    )
    actions = 517 if env["hold_mode"] == "drop_wait" else 512
    summary = summarize(rows, result, actions=actions)
    for row in rows:
        counts = row["histogram"]
        check(
            sum(counts[:512]) == row["drops"] and sum(counts[512:]) == row["waits"],
            "drop/wait distribution",
        )
    check(all(c["status"] == "censored" for c in partial), "partial cycle outcome")
    latest = {}
    states = Counter()
    ordinary = 0
    score = 0
    counts = Counter()
    for c in (*cycles, *partial):
        ep = c["episode_id"]
        prev = latest.get(ep)
        check(
            c["status"] in ("success", "gameover", "censored")
            and c["cycle_id"] == (prev["cycle_id"] + 1 if prev else 0),
            "duplicate or unknown cycle",
        )
        if prev:
            check(
                prev["status"] == "success"
                and prev["seed"] == c["seed"]
                and prev["slot"] == c["slot"]
                and prev["policy_version"] <= c["policy_version"]
                and all(
                    c["start_" + u] == prev["end_" + u]
                    for u in ("tick", "decision", "drop")
                ),
                "discontinuous cycle boundary",
            )
        else:
            check(
                c["start_decision"] == 0
                and (
                    c.get("start_kind", "empty") != "empty"
                    or (c["start_drop"] == 0 and c["start_tick"] == 0)
                ),
                "invalid start counters",
            )
        latest[ep] = c
        check(
            0 <= c["policy_version"] == c["model_version"] < len(rows), "cycle version"
        )
        for unit in ("tick", "decision", "drop"):
            n = c[unit + "s"]
            check(
                type(n) is int
                and n >= 0
                and c["end_" + unit] - c["start_" + unit] == n,
                "cycle interval",
            )
            counts[unit] += n
        score += c["score_delta"]
        states[c["status"]] += 1
        if c["status"] == "gameover" and c.get("start_kind", "empty") == "empty":
            ordinary += 1
    check(
        all(c["status"] != "success" for c in latest.values()),
        "missing post-removal tail",
    )
    check(
        counts["decision"]
        == summary["decisions"]
        == result["total_drops"] + result["total_waits"]
        and counts["tick"] == summary["ticks"]
        and counts["drop"] == result["total_drops"]
        and ordinary == summary["all"]["games"]
        and states["success"]
        == result["total_removals"]
        == sum(x["cycle_events"] for x in rows)
        and states["censored"] == summary["truncated"] + len(partial)
        and score == sum(x["raw_score"] for x in rows),
        "cycle records do not reconcile with training",
    )
    return dict(
        bins_used=summary["bins_used"],
        complete=states["gameover"],
        ordinary_games=ordinary,
        restored_games=states["gameover"] - ordinary,
        partial=len(partial),
        truncated=summary["truncated"],
        earned_score=score,
    )


def ledger(db, ids):
    """Only completed study jobs are eligible. This command never loads a model."""
    check(
        1 <= len(ids) <= 512 and len(set(ids)) == len(ids),
        "expected 1–512 distinct runs",
    )
    return [training_row(db, j) for j in ids]


def training_row(db, j):
    q = db.request(j)
    check(
        q.job_type == "rl_train"
        and q.config_id.startswith("nm-")
        and db.job(j)["state"] == "succeeded",
        "completed PPO study required",
    )
    root = run_dir(j, db.root)
    kinds = (
        "manifest",
        "result",
        "metrics",
        "cycles",
        "censored",
        "scores",
        "actor",
        "search-model",
        "best",
        "latest",
    )
    available = db.artifacts(j)
    if any(x["kind"] == "curriculum" for x in available):
        kinds += ("curriculum",)
    files = [db.artifact(x["id"]) for x in available if x["kind"] in kinds]
    records = {x["kind"]: x for x in files}
    check(
        len(files) == len(kinds)
        and set(records) == set(kinds)
        and all(x["job"] == j for x in files),
        "missing or ambiguous training artifacts",
    )

    def content(k):
        a = records[k]
        return checked(confined(root, a["path"]), a["hash"])[0]

    def journal(k):
        raw = content(k)
        check(not raw or raw.endswith(b"\n"), "incomplete training journal")
        return [json.loads(s) for s in raw.splitlines()]

    meta = json.loads(content("manifest"))
    report = json.loads(content("result"))
    study = meta["resolved"]
    spec = study["experiment"]
    check(
        meta["fingerprint"] == fingerprint(q)
        and meta["request"] == q.model_dump(mode="json")
        and meta["git"] == report["commit"] == q.git_commit
        and report["config_id"] == q.config_id
        and report["job_id"] == j
        and spec["kind"] == "ppo"
        and spec["split"] == "val",
        "unexpected training identity",
    )
    hashes = {}
    for kind in ("actor", "search-model", "best", "latest"):
        file = records[kind]
        hashes[kind] = digest(confined(root, file["path"]))
        check(hashes[kind] == file["hash"], "checkpoint drift")
    r = report["result"]
    check(r["actor_sha256"] == hashes["actor"], "actor identity")
    v = r["validation"]
    scores = json.loads(content("scores"))
    check(
        len(scores) == spec["val_games"] == v["n"]
        and all(
            row["model_version"] == f"{j}-{v['epoch']}"
            and row["split"] == "val"
            and row["episode"] == i
            for i, row in enumerate(scores)
        ),
        "unexpected validation identity",
    )
    rows = journal("metrics")
    tails, matched = verify_starts(
        study,
        json.loads(content("censored")),
        json.loads(content("curriculum")) if "curriculum" in records else None,
    )
    info = reconcile(rows, r, journal("cycles"), tails, study["env"])
    return dict(
        run=j,
        experiment=q.config_id,
        seed=q.seed,
        commit=q.git_commit,
        budget=spec["budget"],
        decisions=r["decisions"],
        epochs=r["epochs"],
        training_error=r["errors"],
        illegal=v["illegal"],
        valid=r["decisions"] == spec["budget"]
        and not r["errors"]
        and not v["illegal"]
        and v["natural_n"] == v["n"]
        and not v.get("errors"),
        **info,
        matched_legacy_starts=matched,
        training_peak=r["training_peak"],
        mean_completed_score=r.get("training_average"),
        top=r["top_tier_games"],
        removals=r["total_removals"],
        drops=r["total_drops"],
        waits=r["total_waits"],
        ticks=r["total_ticks"],
        elapsed_s=report["elapsed"],
        train_s=r["seconds"],
        samples_s=r["samples_s"],
        version=v["epoch"],
        best_val=r["best_val"],
        mean_val=v["mean_score"],
        median_val=v["median_score"],
        mean_drops=v["mean_drops"],
        natural_n=v["natural_n"],
        updates=r["step"],
        params=r["params"],
        resumed=r["resumed"],
        search_calls=r["search_calls"],
        model_sha256=hashes["search-model"],
        policy_only_sha256=hashes["actor"],
        best_sha256=hashes["best"],
        latest_sha256=hashes["latest"],
    )
