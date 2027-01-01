"""Operator projections. Never serve a raw checkpoint, replay or arbitrary filename."""

import gzip
import hashlib
import io
import json
import math
from datetime import datetime

from experiment_runtime.paths import confined, run_dir
from experiment_runtime.profiles import RECIPES
from planning.long_horizon.protocol import read_protocol
from planning.spatial.stages import LIMITS, WINDOWS

from .experiments import numbers, safe_name, sealed
from .read import bounded_read, last_event

PREFIX = ("nm-lh-", "nm-spatial-")
MIB = 1024**2
METRICS = ("corner", "pair", "ladder", "open", "trap_avoid", "safety")
POINTS = """epoch updates total_updates added_decisions total_decisions added_drops total_drops added_ticks
total_ticks elapsed_s total_wall_s mean median p10 p90 mean_low mean_high median_low median_high
top first repeat clear_per_1000 mean_drops censored latency_p95_ms entropy entropy_normalized
explained_variance clip_fraction kl grad_norm actor_loss critic_loss target_std gae_std lr
base_mean shaping_mean shaping_abs_p95 shaping_over_score train_reward_mean strategy_e spatial_s
samples_s env_decisions_s physics_ticks_s rss_bytes driver_bytes mps_bytes""".split()
SUMMARY = """n mean median p10 p90 p25 p75 iqr top10_mean mean_drops mean_ticks top first repeat clears
first_n repeat_n censored failures illegal clear_per_1000 score_per_drop score_per_second""".split()
GAME = """drops score ticks number_removed first_high_stage_drop first_clear_drop second_clear_drop
illegal max_tier waits merges same_drop_extensions min_margin""".split()
TIMELINE = """drop_id cycle_id tick elapsed_ticks raw_score_delta raw_score_total base_reward_norm
discount shaping_delta policy_reward action_x wait_ticks merges clears e_before e_after""".split()


def artifact(db, j, kind, limit=2 * MIB, *, lines=False):
    row = db.db.execute(
        "select * from artifacts where job=? and kind=? order by rowid desc limit 1",
        (j, kind),
    ).fetchone()
    if not row or not 0 <= row["bytes"] <= limit:
        raise ValueError("missing or oversized report")
    raw = bounded_read(confined(run_dir(j, db.root), row["path"]), limit)
    if len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["hash"]:
        raise ValueError("changed report")
    return [json.loads(q) for q in raw.splitlines() if q] if lines else json.loads(raw)


def study_info(db, req, status):
    if not req.config_id.startswith(PREFIX):
        raise KeyError("not a strategy run")
    if status["state"] == "succeeded":
        record = sealed(db, req.job_id, "manifest")
        if (
            record["config_hash"] != req.config_hash
            or record["request"]["job_id"] != req.job_id
            or record["git"] != req.git_commit
        ):
            raise ValueError("unverified job")
        return record["resolved"]
    cfg = RECIPES.get(req.config_id)
    if cfg is None:
        raise KeyError("no active recipe")
    return cfg["options"]["study"]


def metric_row(data):
    latency = data.get("latency_ms") or {}
    p95 = (
        latency[1]
        if isinstance(latency, list) and len(latency) == 3
        else latency.get("p95")
    )
    return numbers(data, SUMMARY) | numbers(dict(p95=p95), ("p95",))


def run_row(db, j):
    req, status = db.request(j), db.job(j)
    row = dict(
        id=j,
        config=req.config_id,
        git=req.git_commit[:9],
        seed=req.seed,
        state=status["state"],
        stage=status["stage"],
        reason=safe_name(status["reason_code"]),
        parent=req.checkpoint_id,
        wall_cap=req.limits.max_wall_seconds,
        created=req.created_at_utc,
    )
    try:
        study = study_info(db, req, status)
        ev = study.get("evaluation", {})
        design = study.get("design", {})
        experiment = study["experiment"]
        panel = ev.get("panel", "val" if design else experiment["kind"])
        row.update(
            panel=safe_name(panel),
            arm=safe_name(design.get("arm")),
            phase=design.get("stage"),
            init=safe_name(design.get("initialization")),
            replicate=ev.get("replicate", 0),
        )
        if status["state"] == "succeeded":
            body = sealed(db, j, "result")
            if body["job_id"] != j:
                raise ValueError("mismatched result")
            result = body["result"]
            row.update(numbers(body, ("elapsed",)))
            if design:
                summary = result["final_validation"]
                row.update(
                    numbers(
                        dict(
                            mean=summary["mean_score"],
                            median=summary["median_score"],
                            mean_drops=summary["mean_drops"],
                            clears=summary["double_removals"],
                            p95=summary["decision_p95_ms"],
                            n=experiment["val_games"],
                        ),
                        SUMMARY + ["p95"],
                    )
                )
                row.update(numbers(result, ("decisions", "total_drops", "total_ticks")))
            elif panel == "baseline":
                row.update(numbers(result, ("mean",)))
                row["n"] = result["reproduced"]
            elif panel == "stage_archive":
                row.update(numbers(dict(n=result["episodes"]), ("n",)))
            elif ev:
                row.update(metric_row(result))
                parent = db.artifact(req.checkpoint_id)["job"]
                origin = sealed(db, parent, "manifest")
                d = origin["resolved"]["design"]
                row.update(
                    training_job=parent,
                    seed=origin["request"]["seed"],
                    arm=safe_name(d["arm"]),
                    phase=d["stage"],
                    init=safe_name(d["initialization"]),
                )
                if (ev.get("pin") or {}).get("epoch") == 0 and d["arm"] == "a":
                    row.update(arm="s0", phase=0, init="actor")
            row["verified"] = True
        else:
            event = last_event(db, "progress", j)[1] or {}
            row.update(
                numbers(
                    {k: q["value"] for k, q in event.get("metrics", {}).items()},
                    ("max_rss", "rss_tree", "elapsed", "done", "total"),
                )
            )
    except (ValueError, TypeError, AttributeError, OSError, KeyError):
        row.update(reason="unverified_summary", verified=False)
    return row


def listing(db, limit, before):
    rows = db.db.execute(
        """select j.id,j.seq from jobs j join requests r on r.id=j.id
         where j.seq < ? and (json_extract(r.body,'$.config_id') like 'nm-lh-%'
         or json_extract(r.body,'$.config_id') like 'nm-spatial-%')
         order by j.seq desc limit ?""",
        (before, limit + 1),
    ).fetchall()
    p = read_protocol()
    return dict(
        items=[run_row(db, r[0]) for r in rows[:limit]],
        next_cursor=rows[limit - 1][1] if len(rows) > limit else None,
        budget=numbers(
            p,
            (
                "max_total_gpu_hours",
                "max_total_wall_hours",
                "max_disk_gb",
                "minimum_stage",
                "maximum_stage",
            ),
        ),
        decisions=p["additional_decisions"],
        version=p["version"],
    )


def milestone(q):
    b = q.get("baseline", q.get("window", {}))
    slope = b.get("slopes", {}).get("median", {})
    return dict(
        status=safe_name(q.get("status")),
        signal=safe_name(q.get("signal")),
        reason=safe_name(q.get("reason")),
        pre=[x for x in b.get("pre", [])[:12] if type(x) is int],
        interval=[x for x in q.get("interval", [])[:2] if type(x) is int],
        **numbers(q, ("epoch", "through", "growth", "persistence", "confirmation")),
        **numbers(
            dict(slope=slope.get("slope"), reference=b.get("reference")),
            ("slope", "reference"),
        ),
    )


def game_row(r):
    seed = r["seed"]
    if type(seed) is not int:
        raise ValueError("invalid panel seed")
    return numbers(r, GAME) | dict(
        seed=str(seed),
        termination=safe_name(r.get("termination_reason")),
        top=bool(r.get("watermelon")),
        **numbers(r, ["drop_mean_" + k for k in METRICS]),
    )


def stage_table(data, group, config=None):
    """Only display counters and known milestone names from registered summaries."""
    totals = numbers(
        data,
        (
            "games",
            "seeds",
            "max_mass",
            "max_live_mass",
            "censored",
            "birth_games",
            "two_top_events",
            "clear_games",
            "first_clear_live",
        ),
    )
    if not 0 < totals.get("games", 0) <= 10000:
        raise ValueError("stage panel size")
    milestones = {}
    for key, threshold in LIMITS.items():
        stage = numbers(
            data["stages"][key],
            ("threshold", "through_last", "eligible", "held", "rate", "median_extra"),
        )
        if stage["threshold"] != threshold or not (
            0
            <= stage["held"]
            <= stage["eligible"]
            <= stage["through_last"]
            <= totals["games"]
        ):
            raise ValueError("inconsistent stage counts")
        milestones[key] = stage
    windows = []
    for q in data["windows"]:
        if (
            q["origin"] == "eligible"
            and q["target"] in (*LIMITS, "clear")
            and q["horizon"] in WINDOWS
        ):
            windows.append(
                dict(
                    target=q["target"],
                    **numbers(
                        q,
                        (
                            "horizon",
                            "entries",
                            "immediate",
                            "alive",
                            "reached",
                            "sustained",
                            "alive_censored",
                            "reached_censored",
                            "sustained_censored",
                        ),
                    ),
                )
            )
    return dict(
        group=group, config=config, milestones=milestones, windows=windows, **totals
    )


def archive_tables(study, data, games):
    configs = {q["config"] for q in study["archive"]["refs"]} | {"high-stage"}
    allowed = ("historical", "s0", "final", "curve", "selected", "enriched")
    groups = data["groups"]
    if (
        not set(groups) <= set(allowed)
        or sum(q["games"] for q in groups.values()) != games
    ):
        raise ValueError("invalid stage archive")
    out = []
    for group in allowed:
        if group not in groups:
            continue
        out.append(stage_table(groups[group], group))
        parts = [q for q in data["by_config"] if q["group"] == group]
        if (
            sum(q["games"] for q in parts) != groups[group]["games"]
            or len({q["config"] for q in parts}) != len(parts)
            or any(
                q["config"] not in configs or not safe_name(q["config"]) for q in parts
            )
        ):
            raise ValueError("invalid stage breakdown")
        if len(parts) > 1:
            out.extend(stage_table(q, group, q["config"]) for q in parts)
    return out


def details(db, j):
    req, status = db.request(j), db.job(j)
    study = study_info(db, req, status)
    row = run_row(db, j)
    done = status["state"] == "succeeded"
    out = dict(job=row, points=[], changes=[], games=[], sensitivity={})
    if done and not row.get("verified"):
        raise ValueError("incomplete evidence")
    if "design" in study:
        item = study["design"]
        out.update(
            gamma=study["ppo"]["gamma"],
            potential_scale=study["spatial"]["config"]["potential_scale"]
            if study["spatial"]["reward_mode"] in ("potential", "strategy_only")
            else 0.0,
            variant=safe_name(study["spatial"].get("arm")),
            end_epoch=item["end_epoch"],
        )
        if done:
            index = artifact(db, j, "checkpoint-index")
            meta = artifact(db, j, "run-manifest")
            fork = meta["initialization"]
            out.update(
                remaining=numbers(
                    meta.get("remaining_at_admission") or {},
                    ("gpu_seconds", "wall_seconds", "disk_bytes"),
                ),
                optimizer_reset=bool(fork["optimizer_reset"]),
                critic_reset=bool(fork["critic_reset"]),
                rng=safe_name(fork.get("rng")),
                schedule=safe_name(fork.get("scheduler")),
                predecessor=safe_name(fork.get("previous", {}).get("job")),
            )
            events = artifact(db, j, "change-points", lines=True)
            out["changes"] = [milestone(q) for q in events[-96:]]
        else:
            target = confined(run_dir(j, db.root), "checkpoint_index.json")
            if not target.is_file():
                return out
            index = json.loads(bounded_read(target))
        for record in index["checkpoints"][-96:]:
            if record["job_id"] != j or record["run_config"] != req.config_hash:
                raise ValueError("checkpoint outside requested run")
            if record["valid"] and record["validation"]:
                out["points"].append(
                    numbers(record, POINTS)
                    | dict(
                        gate=safe_name(record.get("gate")),
                        time=datetime.fromisoformat(record["time"]).isoformat(),
                        best=bool(record.get("best")),
                        milestone=bool(record["milestone"]),
                    )
                )
        if done:
            out["games"] = [
                game_row(r) for r in artifact(db, j, "scores", 8 * MIB)[:128]
            ]
    elif "archive" in study and done:
        out["stage_metrics"] = archive_tables(
            study, artifact(db, j, "stage-metrics"), row["n"]
        )
    elif "evaluation" in study and done:
        if row["panel"] == "screen":
            data = artifact(db, j, "paired-visual")
            out["visual"] = numbers(
                data["summary"],
                (
                    "unknown",
                    "objects",
                    "matched",
                    "missed",
                    "extra",
                    "rejected",
                    "mean_position_error",
                    "class_error",
                    "e_mae",
                ),
            )
            out["frames"] = len(data["frames"])
        else:
            meta = artifact(db, j, "run-manifest")
            out["sensitivity"] = {
                k: metric_row(value["summary"])
                for k, value in meta["results"].items()
                if k
                in (
                    "clean",
                    "measured",
                    "coordinates",
                    "missing",
                    "class",
                    "delay_1",
                    "delay_2",
                )
            }
            games = artifact(db, j, "scores", 8 * MIB)
            out["stage_metrics"] = [
                stage_table(meta["results"][k]["stages"], k)
                for k in out["sensitivity"]
                if "stages" in meta["results"][k]
            ]
            if any(q["games"] != len(games) for q in out["stage_metrics"]):
                raise ValueError("unpaired stage summary")
            if [r["seed"] for r in games] != meta["seeds"] or len(games) > 128:
                raise ValueError("unpaired observation set")
            out["games"] = [game_row(r) for r in games]
            out["replay"] = True
    return out


def finite(values, n):
    if len(values) > n or any(
        type(x) not in (float, int) or not math.isfinite(x) for x in values
    ):
        raise ValueError("invalid geometry")
    return list(values)


def board(r):
    if len(r["objects"]) > 256 or len(r["pairs"]) > 256:
        raise ValueError("board limit")
    return numbers(
        r,
        ("width", "height", "tick", "current", "upcoming", "total", "action_x", "drop"),
    ) | dict(
        estimated=bool(r.get("estimated")),
        metrics=numbers(r["metrics"], METRICS),
        diagnostic=numbers(
            r["diagnostic"], ("margin", "width", "trap_ratio", "pair_row", "opposite")
        ),
        validity=numbers(
            r["validity"], ("rejected", "boundary_overlap", "unknown_contact")
        ),
        objects=[
            numbers(
                x,
                (
                    "kind",
                    "x",
                    "y",
                    "r",
                    "left",
                    "right",
                    "floor",
                    "confidence",
                    "corner",
                    "trapped",
                    "ladder",
                ),
            )
            | dict(large=bool(x["large"]), lateral_trap=bool(x["lateral_trap"]))
            for x in r["objects"]
        ],
        pairs=[numbers(x, ("i", "j", "gap", "blockers", "score")) for x in r["pairs"]],
        ladder=finite(r["ladder"], 256),
        rays=[
            numbers(x, ("radius",))
            | dict(x=finite(x["x"], 512), height=finite(x["height"], 512))
            for x in r["rays"][:4]
        ],
    )


def replay(db, j, offset):
    req, status = db.request(j), db.job(j)
    if status["state"] != "succeeded":
        raise KeyError("only sealed replays")
    study = study_info(db, req, status)
    if "evaluation" not in study:
        raise KeyError("no paired frames")
    if study["evaluation"]["panel"] == "screen":
        frames = artifact(db, j, "paired-visual")["frames"]
        if offset >= len(frames):
            raise KeyError("no visual frame")
        f = frames[offset]
        return dict(
            count=len(frames),
            reference=board(f["reference"]),
            estimate=board(f["estimate"]),
            bounds=finite(f["bounds"], 2),
            **numbers(f, ("tick", "episode", "reference_bin", "estimate_bin")),
        )
    row = artifact(db, j, "replay-index", 8 * MIB)["clean"][0]
    # A fixed episode and fixed path, never a URL- or manifest-supplied filename.
    rel = "replays/clean/000.json.gz"
    data = bounded_read(confined(run_dir(j, db.root), rel), 6 * MIB)
    if (
        row["episode"] != 0
        or row["file"] != rel
        or hashlib.sha256(data).hexdigest() != row["sha256"]
    ):
        raise ValueError("unsealed episode")
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        raw = stream.read(20 * MIB + 1)
    if len(raw) > 20 * MIB:
        raise ValueError("oversized episode")
    item = json.loads(raw)
    frames = item["replay"]["frames"]
    if item["game"]["seed"] != row["seed"] or offset >= len(frames):
        raise KeyError("no paired frame")
    segment = frames[offset : offset + 12]
    out = dict(
        seed=str(row["seed"]),
        offset=offset,
        count=len(frames),
        frames=[board(x) for x in segment],
    )
    if offset == 0:
        out["timeline"] = [
            numbers(x, TIMELINE + ["before_" + k for k in METRICS])
            | dict(terminated=bool(x["terminated"]), truncated=bool(x["truncated"]))
            for x in item["decisions"][:600]
        ]
    return out
