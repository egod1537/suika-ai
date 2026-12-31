"""Read completed classic PPO results and verify exported training artifacts.

No model loading, browser, policy inference or simulator is required.
"""

import argparse
import json
import math
from contextlib import closing

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import run_dir
from experiment_runtime.store import Store
from perception.data.schemas import digest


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


def summarize(rows, result):
    check(len(rows) == result["epochs"] > 0, "incomplete log")
    check(
        result["action_bins"] == 512 and result["search_calls"] == 0, "action contract"
    )
    hist = [0] * 512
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
            len(counts) == 512 and all(type(v) is int and v >= 0 for v in counts),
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
        bins_used=sum(x > 0 for x in hist),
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


def verify_games(file, job, report, identity):
    saved = json.loads(file.read_bytes())
    check(
        saved["format"] == "ppo-training-games-v1"
        and saved["job"] == job
        and saved["identity"] == identity,
        "training games provenance",
    )
    check(
        saved["source"] == "on-policy" and saved["action_mode"] == "sample",
        "trajectory mode",
    )
    selected = saved["games"]
    check(selected.get("peak", {}).get("score") == report["peak"], "peak trajectory")
    check(
        ("first_top" in selected)
        == ("best_top" in selected)
        == bool(report["top_games"]),
        "missing top game",
    )
    for key, row in selected.items():
        check(row.pop("sha256") == digest_obj(row), "trajectory checksum")
        check(
            key in ("peak", "best_top", "first_top")
            and (key == "peak" or row["top_tier"]),
            "trajectory tier",
        )
        check(
            len(row["actions"]) == row["last_step"] - row["first_step"] + 1
            and row["actions"]
            and all(type(a) is int and 0 <= a < 512 for a in row["actions"]),
            "trajectory length",
        )
        check(
            0 < row["first_step"] <= row["last_step"]
            and row["first_policy_version"]
            == (row["first_step"] - 1) // saved["horizon"]
            and row["last_policy_version"]
            == (row["last_step"] - 1) // saved["horizon"],
            "policy version range",
        )
    return {
        key: dict(score=row["score"], length=len(row["actions"]), top=row["top_tier"])
        for key, row in selected.items()
    }


def report(db, job):
    req = db.request(job)
    check(
        db.job(job)["state"] == "succeeded"
        and req.job_type == "rl_train"
        and req.profile_id == "classic512",
        "expected a completed Classic PPO run",
    )
    path = run_dir(job, db.root)
    artifacts = {a["kind"]: a for a in db.artifacts(job)}

    def verified(kind, name):
        p = path / name
        check(
            p.is_file()
            and not p.is_symlink()
            and p.stat().st_size == artifacts[kind]["bytes"]
            and digest(p) == artifacts[kind]["hash"],
            "unverified artifact " + kind,
        )
        return p

    result = json.loads(verified("result", "result.json").read_bytes())["result"]
    export = json.loads(verified("export", "export.json").read_bytes())
    verified("actor", "actor.weights.pt")
    verified("search-model", "policy.weights.pt")
    identity = export["identity"]
    check(
        identity["git"] == req.git_commit
        and identity["seed"] == req.seed
        and identity["configuration"] == req.config_hash
        and identity["spec"] == export["spec"],
        "policy provenance",
    )
    check(
        not export["critic_in_actor"]
        and export["search_calls"] == 0
        and export["actor_sha256"]
        == artifacts["actor"]["hash"]
        == result["actor_sha256"]
        and export["training_sha256"] == artifacts["search-model"]["hash"],
        "policy export",
    )
    with (path / "epochs.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    stats = summarize(rows, result)
    check(1 <= export["version"] <= len(rows), "exported version")
    chosen = rows[export["version"] - 1]
    check(
        chosen["step"] == export["step"] and chosen["val_score"] == result["best_val"],
        "selected checkpoint",
    )
    if "total_perturbed_inputs" in result:
        check(
            chosen["eligible_for_export"]
            and chosen["noise_fraction"] >= 0.8
            and chosen["total_perturbed_objects"] > 0,
            "undertrained noise export",
        )
        exposure = {}
        for k in (
            "perturbed_inputs",
            "perturbed_objects",
            "relabeled_objects",
            "inserted_objects",
            "missed_objects",
        ):
            exposure[k] = sum(row[k] for row in rows)
            check(exposure[k] == result["total_" + k], "noise exposure count")
        check(0 < exposure["perturbed_inputs"] <= stats["decisions"], "noise extent")
        stats["sensor"] = exposure
    if "training-games" in artifacts:
        stats["highlights"] = verify_games(
            verified("training-games", "training-games.json"), job, stats, identity
        )
    return dict(
        job=job,
        recipe=req.config_id,
        seed=req.seed,
        head=export["spec"]["head"],
        version=export["version"],
        actor_sha256=export["actor_sha256"],
        **stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    check(len(set(args.jobs)) == len(args.jobs), "duplicate job")
    with closing(Store(readonly=True)) as db:
        runs = [report(db, j) for j in args.jobs]
    print(
        json.dumps(
            dict(
                runs=runs,
                total_decisions=sum(x["decisions"] for x in runs),
                total_games=sum(x["all"]["games"] for x in runs),
                total_updates=sum(x["updates"] for x in runs),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
