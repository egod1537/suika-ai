"""Private, bounded study deltas. Raw manifests, trajectories and inputs stay local."""

import hashlib
import json
import math
import re

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import confined, run_dir
from experiment_runtime.profiles import RECIPES, recipe_digest

from .read import bounded_read, last_event

TRAIN = """epoch epochs step decisions total_ticks total_updates total_drops total_waits total_episodes
total_removals top_tier_games training_average training_peak errors params samples_s action_bins
entropy actor_loss critic_loss loss kl grad_norm clip_fraction gae_std gae_mean reward raw_reward
raw_score score_mean score_median score_per_drop return_mae val_score val_mean val_p95_ms
ppo_grad aux_grad explained_variance td_abs cycle_n cycle_positives cycle_auroc cycle_average_precision
cycle_brier cycle_ece survival_n survival_positives survival_auroc survival_average_precision survival_brier survival_ece
starts_empty starts_mid starts_watermelon starts_near starts_post curriculum_level ordinary_games
probability_empty probability_mid probability_late
val_success_rate seconds wait_score teacher_samples top1 top3 val_ce train_decisions val_decisions examples""".split()
EVAL = """n scored_n natural_n mean_final_score mean_score median_score max_score score_per_drop
score_q1 score_q3 complete_rate failure_rate gameover_rate success_rate repeat_rate conditional_repeat_rate
illegal errors mean_drops mean_ticks max_tier top_rate double_removals removals_per_1000 max_streak
failed_cycles censored_cycles mean_first_height p50_ms p95_ms p99_ms median_duration_ticks
decisions ticks drops waits simulations decisions_s physics_ticks_s drops_s simulations_s mean_depth elapsed_s
f1 recall precision small_recall center_px coverage vx_mae vy_mae omega_mae theta_mae ax_mae ay_mae
alpha_mae latency_p95_ms frames teacher_samples windows eligible episodes episodes_with_estimate
both_drop estimated_waits reference_waits identical delta_x within wait_flip total_variation current_accuracy next_accuracy
samples first_tops observed_removals accessible_fraction mean_contacts wedge_fraction risk_merges chain_steps
completed failures censored completed_tops removals nominal_hold hold_median hold_p95 hold_exact hold_over
extra_points extra_merges extra_ticks selected_epoch center_distance_px_mae late_f1 late_small tier9_f1 tier10_f1""".split()


def numbers(data, keys):
    return {
        k: v
        for k in keys
        if type(v := data.get(k)) in (float, int) and math.isfinite(v)
    }


def safe_name(v):
    if isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", v):
        return v


def sealed(db, j, kind):
    row = db.db.execute(
        "select * from artifacts where job=? and kind=? order by rowid desc limit 1",
        (j, kind),
    ).fetchone()
    if not row:
        raise ValueError("missing data")
    raw = bounded_read(confined(run_dir(j, db.root), row["path"]), 128 * 1024)
    if len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["hash"]:
        raise ValueError("digest mismatch")
    return json.loads(raw)


def config(study):
    e, model, env = study["experiment"], study["model"], study["env"]
    split = e["split"]
    n = e.get("n", e.get("val_games"))
    keys = (
        "decision_limit_eval",
        "tick_limit_eval",
        "max_drops",
        "max_time_per_episode_s",
        "hz",
    )
    seed = e.get("collection_seed", study["seeds"].get(split))
    screen = e["kind"] in ("decisions", "sensor", "response")
    evaluation_mode = e.get("validation_observation", model["observation"])
    probe = None
    if e["kind"] == "diagnostics":
        evaluation_mode = "trace"
        if e.get("training_collection"):
            seed = (
                None  # individual stochastic training seeds, never a validation cohort
            )
    if e["kind"] == "web_diagnostics":
        evaluation_mode = "rgb_replay"
        seed = e["suite_seed"]
    if e["kind"] in ("rare", "supplement"):
        evaluation_mode = "late_camera"
        seed = study["seeds"]["perception"]
    if screen:
        probe = (
            "motion"
            if e.get("dynamics") or e.get("motion_sha")
            else "guide"
            if e.get("saved_cue")
            else "standard"
        )
        if e.get("ordinary"):
            probe += "_late"
    condition = [
        split,
        e.get("initialization"),
        seed,
        ("screen", e["per"], probe) if screen else e["kind"],
        n,
        evaluation_mode,
        e.get("budget"),
        e["stage"],
        {k: env[k] for k in keys},
    ]
    diff = {}
    for k, v in e.get("changes", {}).items():
        if safe_name(k) and (safe_name(v) or type(v) in (int, float, bool)):
            diff[k] = v
    return dict(
        kind=safe_name(e["kind"]),
        phase=safe_name(e["stage"]),
        split=safe_name(split),
        diff=diff,
        cohort=digest_obj(condition)[:12],
        budget=e.get("budget"),
        target=n,
        eval_seed=seed,
        within_world=e.get("within_world") if screen else None,
        model=safe_name(model["head"]),
        encoder=safe_name(model["encoder"]),
        feature=safe_name(model["feature_set"]),
        auxiliary=safe_name(model["auxiliary"]),
        strategy=safe_name(model["strategy"]),
        reward=safe_name(study["reward"]["name"]),
        action=safe_name(env["hold_mode"]),
        observation=safe_name(evaluation_mode),
        probe=probe,
        initialization=safe_name(e.get("initialization")),
        search=safe_name(e.get("criterion", study["search"]["kind"]))
        if e["kind"] in ("search", "teacher")
        else None,
        simulations=study["search"]["simulations"]
        if e["kind"] in ("search", "teacher")
        else None,
    )


def screen_architecture(cfg, result):
    arch = result.get("architecture", {})
    for field, name in (
        ("model", "head"),
        ("encoder", "encoder"),
        ("feature", "feature_set"),
        ("strategy", "strategy"),
        ("auxiliary", "auxiliary"),
    ):
        if parsed := safe_name(arch.get(name)):
            cfg[field] = parsed
    cfg["action"] = safe_name(result.get("action_mode"))
    cfg["reward"] = None


def evaluation(v):
    out = numbers(v, EVAL)
    if type(v.get("eligible")) is bool:
        out["eligible_fit"] = int(v["eligible"])
    if isinstance(v.get("motion_masked"), dict):
        out.update(
            {
                "motion_" + k: x
                for k, x in numbers(
                    v["motion_masked"],
                    ("identical", "delta_x", "within", "total_variation"),
                ).items()
            }
        )
    for name in ("actor_ms", "latency_ms"):
        out.update(
            {
                name + "_" + k: x
                for k, x in numbers(v.get(name, {}), ("p50", "p95", "p99")).items()
            }
        )
    out.update(
        numbers(
            v.get("residual", {}), ("height", "clearance", "occupancy", "open_width")
        )
    )
    for name, key in [
        ("success", "successful_cycle_quartiles"),
        ("failed", "failed_cycle_quartiles"),
    ]:
        xs = v.get(key, {}).get("drops", [])
        out.update(
            numbers(
                dict(zip([name + "_q1", name + "_median", name + "_q3"], xs)),
                [name + "_q1", name + "_median", name + "_q3"],
            )
        )
    out.update(
        {
            "wait_" + k: n
            for k, n in numbers(
                v.get("wait_ticks_hist", {}), ("3", "5", "13", "25", "50")
            ).items()
        }
    )
    return out


def snapshot(db, j):
    request, status = db.request(j), db.job(j)
    runs = dict(
        id=j,
        seq=status["metrics_seq"],
        state=status["state"],
        stage=status["stage"],
        reason=status["reason_code"],
        created=request.created_at_utc,
        seed=request.seed,
        name=request.config_id,
        hash=request.config_hash,
        git=request.git_commit[:9],
        parent=request.checkpoint_id or request.dataset_id,
        dependencies=request.depends_on,
        workers=request.resources.cpu_workers,
        wall_cap=request.limits.max_wall_seconds,
        train={},
        evaluation={},
        verified=False,
    )
    progress = last_event(db, "progress", j)[1] or {}
    runs.update(
        numbers(
            {k: v["value"] for k, v in progress.get("metrics", {}).items()},
            (
                "max_rss",
                "rss_tree",
                "driver_allocated_memory",
                "elapsed",
                "done",
                "total",
            ),
        )
    )
    metric = db.db.execute(
        """select body from events where job=? and kind='metric' and
        json_extract(body,'$.stage')='epoch' order by seq desc limit 1""",
        (j,),
    ).fetchone()
    if metric:
        runs["train"] = numbers(
            {k: v["value"] for k, v in json.loads(metric[0])["metrics"].items()}, TRAIN
        )
    if status["state"] != "succeeded":
        recipe = RECIPES.get(request.config_id)
        if (
            recipe
            and recipe_digest(recipe) == request.config_hash
            and "study" in recipe["options"]
        ):
            runs["config"] = config(recipe["options"]["study"])
        return runs
    try:
        manifest = sealed(db, j, "manifest")
        body = sealed(db, j, "result")
        if (
            manifest["config_hash"] != request.config_hash
            or manifest["request"]["job_id"] != j
            or body["job_id"] != j
            or manifest["git"] != request.git_commit
        ):
            raise ValueError("mismatched job")
        study = manifest["resolved"]
        runs["config"] = config(study)
        result = body["result"]
        runs.update(numbers(body, ("elapsed",)))
        if runs["config"]["kind"] == "response":
            screen_architecture(runs["config"], result)
        if runs["config"]["kind"] in (
            "response",
            "diagnostics",
            "web_diagnostics",
            "actor",
        ):
            src = db.request(
                db.artifact(request.checkpoint_id or request.dataset_id)["job"]
            )
            if runs["config"]["kind"] in ("diagnostics", "web_diagnostics"):
                # The source actor is described by its own sealed experiment.
                # Only the timing contract belongs to the replay configuration.
                for field in (
                    "model",
                    "encoder",
                    "feature",
                    "strategy",
                    "auxiliary",
                    "reward",
                ):
                    runs["config"][field] = None
            runs["source_name"] = safe_name(src.config_id)
            runs["source_seed"] = src.seed
        if runs["config"]["kind"] in ("ppo", "teacher", "imitation"):
            runs["train"].update(numbers(result, TRAIN))
            if runs["config"]["kind"] == "teacher":
                runs["train"].update(
                    numbers(
                        dict(teacher_samples=result.get("train_decisions")),
                        ("teacher_samples",),
                    )
                )
        runs["evaluation"] = evaluation(result.get("validation", result))
        runs["verified"] = True
        runs["actor"] = next(
            (r["id"] for r in db.artifacts(j) if r["kind"] == "actor"), None
        )
        if runs["config"]["split"] == "val":
            runs["decision"] = safe_name(result.get("promotion_reason"))
        if runs["config"]["kind"] == "actor":
            runs["actor"] = request.checkpoint_id
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        runs["reason"] = "unverified_summary"
    return runs


def experiments(db, since, limit, before=0):
    # Backfill only older rows. Never move the live forward cursor backwards.
    if since and before:
        raise ValueError("choose one direction")
    # A consistent read transaction prevents a transition between cursor and row.
    db.db.execute("BEGIN")
    order = "asc" if since else "desc"
    rows = db.db.execute(
        f"""
        select j.id from jobs j join requests r on r.id=j.id
        where j.seq>? and j.seq<? and json_extract(r.body,'$.config_id') like 'nm-%'
          and json_extract(r.body,'$.config_id') <> 'nm-mps-check'
        order by j.seq {order} limit ?""",
        (since, before or 2**53, limit + 1),
    ).fetchall()
    items = [snapshot(db, row[0]) for row in rows[:limit]]
    return dict(
        items=items,
        cursor=max((x["seq"] for x in items), default=since),
        more=bool(since and len(rows) > limit),
        truncated=bool(not since and len(rows) > limit),
    )
