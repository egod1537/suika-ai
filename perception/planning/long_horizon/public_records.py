"""Create reproducible public tables from explicitly selected completed jobs.

Original model states, action journals, browser captures, private operator
details and absolute paths are intentionally omitted. All scores and panels
refer to measured outcomes. Keep raw receipts in the private runtime.
"""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest

from .curves import AXES, identity, load_segment, profile, read, read_lines
from .detect import Point, plateau
from .evidence import JOB
from .freeze import ANALYSIS, PROTOCOL, ensure_core, validate_layout
from .protocol import FOLDER, panel

COLUMNS = (
    "job_id",
    "arm",
    "train_seed",
    "epoch",
    "checkpoint",
    *AXES,
    "updates",
    "total_updates",
    "mean",
    "mean_low",
    "mean_high",
    "median",
    "median_low",
    "median_high",
    "p10",
    "p90",
    "mean_drops",
    "top",
    "first",
    "clear_low",
    "clear_high",
    "repeat",
    "clear_per_1000",
    "censored",
    "base_mean",
    "train_reward_mean",
    "shaping_mean",
    "shaping_abs_p95",
    "shaping_over_score",
    "strategy_e",
    "entropy_normalized",
    "kl",
    "clip_fraction",
    "actor_loss",
    "critic_loss",
    "explained_variance",
    "grad_norm",
    "lr",
    "latency_p95_ms",
    "samples_s",
    "env_decisions_s",
    "physics_ticks_s",
    "rss_bytes",
    "mps_bytes",
    "driver_bytes",
    "milestone",
    "first_clear",
    "gate",
    "sha256",
    "panel_sha",
)
EPISODES = (
    "score",
    "drops",
    "ticks",
    "watermelon",
    "number_removed",
    "termination_reason",
)


def subset(row, fields):
    return {k: row[k] for k in fields}


def table(columns, rows):
    if not rows:
        raise ValueError("no measured observations")
    dest = io.StringIO()
    writer = csv.DictWriter(dest, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if any(isinstance(v, (list, tuple, dict)) for v in row.values()):
            raise ValueError("expected scalar series")
        writer.writerow(row)
    return dest.getvalue()


def export(target, record):
    if not isinstance(record, str):
        record = (
            json.dumps(
                record, sort_keys=True, allow_nan=False, indent=2, ensure_ascii=False
            )
            + "\n"
        )
    if any(
        key in record
        for key in (
            "/Users/",
            "\\Users\\",
            "idempotency_key",
            "requested_by",
            "session_token",
            "actor.weights.pt",
            "env_rng",
            "optimizer_state",
        )
    ):
        raise ValueError("private material in reporting data")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.read_text(encoding="utf8") != record:
        target.write_text(record, encoding="utf8", newline="\n")
    print(target.name, len(record.encode("utf8")), digest(target))


def check_ids(ids):
    if not ids or len(set(ids)) != len(ids) or any(not JOB.fullmatch(j) for j in ids):
        raise ValueError("select a distinct set of completed job identifiers")


def verified(path):
    rec, _ = identity(path)
    sha = rec["files"]
    if (
        not rec["config"].startswith(("nm-lh-", "nm-spatial-"))
        or rec["job"] != path.name
    ):
        raise ValueError("different experiment")
    for key in (
        "result.json",
        "manifest.json",
        "guard_history.jsonl",
        "resource.jsonl",
        "export.json",
        "epochs.jsonl",
        "change_points.jsonl",
        "actor.weights.pt",
        "baseline_manifest.json",
    ):
        if key in sha and digest(path / key) != sha[key]:
            raise ValueError("changed source record")
    if digest(path / "result.json") != rec["artifacts"]["result"]["sha256"]:
        raise ValueError("missing result receipt")
    return rec


def job_card(directory):
    r = verified(directory)
    m = read(directory / "manifest.json")
    doc = read(directory / "result.json")
    if (
        doc["job_id"] != r["job"]
        or doc["config_id"] != r["config"]
        or doc["commit"] != r["git"]
        or m["request"]["config_id"] != r["config"]
    ):
        raise ValueError("different published job")
    stamp = profile(directory)
    if not stamp["attempts"] or stamp["wall_s"] <= 0:
        raise ValueError("missing job time")
    return dict(
        **subset(r, ("job", "config", "config_hash", "git", "seed")),
        **subset(m, ("environment_sha256", "lock_sha256", "native", "versions")),
        cost=stamp,
        limits=m["request"]["limits"],
        resources=m["request"]["resources"],
        hashes={
            k: v["sha256"]
            for k, v in r["artifacts"].items()
            if k
            in {
                "manifest",
                "result",
                "baseline",
                "run-manifest",
                "scores",
                "episode-metrics",
                "cycle-events",
                "checkpoint-index",
                "checkpoint-table",
                "latest",
                "actor",
                "change-points",
                "replay-index",
                "metrics",
            }
        },
    )


def origins(folder, exact):
    check_ids([exact])
    previous = read(FOLDER / "reproduction.json")
    if len(previous) != 3:
        raise ValueError("wrong baseline cohort")
    results = []
    common = None
    for seed, pin in sorted(previous.items(), key=lambda x: int(x[0])):
        directory = folder / pin["job"]
        job = job_card(directory)
        r = read(directory / "baseline_manifest.json")
        if (
            pin["sha256"] != job["hashes"]["baseline"]
            or r["train_seed"] != int(seed)
            or r["validation_reproduced"] != 24
            or r["resume"]["worlds_verified"] != 16
            or r["dirty"]
            or r["counters"]["decisions"] != PROTOCOL["s0_decisions"]
        ):
            raise ValueError("baseline not certified")
        inputs = read(FOLDER / "parents.json")[seed]
        if r["pin"] != inputs:
            raise ValueError("different S0")
        history = []
        points = []
        for row in r["history"]:
            g = row["games"]
            seedset = [q["seed"] for q in g]
            if len(set(seedset)) != 24 or common is not None and seedset != common:
                raise ValueError("incompatible original validation seeds")
            common = seedset
            scores = [q["score"] for q in g]
            first = [int(q["number_removed"] > 0) for q in g]
            points.append(
                Point(
                    pin["job"],
                    row["epoch"],
                    row["decisions"],
                    tuple(seedset),
                    r["source_config"],
                    tuple(scores),
                    tuple(first),
                    all(q["termination_reason"] == "gameover" for q in g),
                )
            )
            history.append(
                dict(
                    **subset(row, ("epoch", "decisions", "file_sha")),
                    scores=scores,
                    first=first,
                    mean=float(np.mean(scores)),
                    median=float(np.median(scores)),
                )
            )
        status = (
            plateau(points[-5:], PROTOCOL)
            if len(points) >= 5 and all(q.valid for q in points[-5:])
            else None
        )
        results.append(
            dict(
                **job,
                baseline=subset(
                    r,
                    (
                        "architecture",
                        "pin",
                        "train_seed",
                        "parameters",
                        "actor_hash",
                        "model_hash",
                        "normalization",
                        "normalizer",
                        "optimizer",
                        "reward_clip",
                        "counters",
                        "decisions_s",
                        "drops_s",
                        "ticks_s",
                        "final_lr",
                        "resume",
                        "rollouts",
                        "wall_s",
                        "updates",
                        "timings",
                        "resources",
                        "source_config",
                        "source_git",
                        "source_lock",
                        "profile_sha",
                        "temperature",
                        "validation_reproduced",
                        "rare",
                    ),
                ),
                history=history,
                window=status,
            )
        )
    d = folder / exact
    check = job_card(d)
    if check["config"] != "nm-lh-exact-41":
        raise ValueError("different resume verification")
    detail = read(d / "result.json")["result"]
    return dict(
        original_panel=common,
        parents=results,
        resume=dict(
            **check,
            measurements=subset(
                detail,
                (
                    "checks",
                    "device",
                    "exact",
                    "first_update",
                    "second_update",
                    "loss_delta",
                    "loss_of_rollouts",
                    "lr",
                    "parameter_max_abs",
                    "source",
                ),
            ),
        ),
    )


def record_training(folder, ids, *, pilots=False):
    check_ids(ids)
    segments = [load_segment(folder / j) for j in ids]
    if pilots:
        if any(s["meta"]["design"]["stage"] != 1 for s in segments):
            raise ValueError("expected P1 records")
    else:
        groups = validate_layout(segments)
        for phase in {k[0] for k in groups}:
            ensure_core(groups, phase)
    models = []
    points = []
    validation = []
    aliases = {}
    for seg in segments:
        m = seg["meta"]
        job = m["job_id"]
        d = m["design"]
        path = folder / job
        card = job_card(path)
        export_meta = read(path / "export.json")
        if (
            export_meta["actor_sha256"] != m["actor_sha256"]
            or export_meta["version"] != m["latest_epoch"]
            or export_meta["search_calls"]
            or export_meta["critic_in_actor"]
            or m["lookahead"]
            or export_meta["policy_id"] != f"{job}-{m['latest_epoch']}"
        ):
            raise ValueError("different final policy")
        history = read_lines(path / "epochs.jsonl")
        if [q["epoch"] for q in history] != list(
            range(d["begin_epoch"] + 1, d["end_epoch"] + 1)
        ):
            raise ValueError("missing training update")
        statuses = read_lines(path / "change_points.jsonl")
        name = (d["arm"], m["train_seed"], d["stage"], card["config"])
        if name in aliases:
            raise ValueError("duplicate training arm")
        aliases[name] = job
        index = read(path / "checkpoint_index.json")
        models.append(
            dict(
                **card,
                run=subset(
                    m,
                    (
                        "experiment_id",
                        "started",
                        "ended",
                        "dirty_flag",
                        "env_profile",
                        "contract",
                        "seed_rule",
                        "initialization",
                        "device",
                        "host",
                        "physics_hz",
                        "reward_hash",
                        "trainer",
                        "stop_reason",
                        "strategy",
                        "counters",
                        "training_stream",
                        "scheduler",
                        "lookahead",
                        "schema",
                        "env",
                        "remaining_at_admission",
                    ),
                ),
                design=subset(
                    d,
                    (
                        "arm",
                        "stage",
                        "begin_epoch",
                        "end_epoch",
                        "selection",
                        "schedule_decisions",
                    ),
                ),
                actor_parameters=export_meta["actor_parameters"],
                audit=dict(
                    steps=len(history),
                    validations=len(seg["rows"]),
                    latest=index["latest"],
                    best_validation=index["best_validation"],
                    events=dict(Counter(q["status"] for q in statuses)),
                    candidates=[
                        q
                        for q in statuses
                        if q["status"]
                        in (
                            "candidate",
                            "needs_fresh",
                            "confirmed",
                            "rejected",
                            "gradual",
                        )
                    ],
                ),
            )
        )
        for q in seg["rows"]:
            points.append({k: q.get(k) for k in COLUMNS})
            games = seg["games"][q["epoch"]]
            if [item["seed"] for item in games] != m["fixed_panel"]:
                raise ValueError("missing paired validation")
            for i, g in enumerate(games):
                validation.append(
                    dict(
                        job_id=job, epoch=q["epoch"], env_index=i, **subset(g, EPISODES)
                    )
                )
    return (
        dict(
            version=PROTOCOL["version"],
            protocol=digest_obj(PROTOCOL),
            analysis=digest_obj(ANALYSIS),
            fixed_seeds=panel(PROTOCOL, "val"),
            models=models,
        ),
        points,
        validation,
    )


def write_training(out, folder, ids, name):
    models, points, validation = record_training(folder, ids, pilots=name == "pilot")
    export(out / f"{name}-runs.json", models)
    export(out / f"{name}-checkpoints.csv", table(COLUMNS, points))
    export(
        out / f"{name}-fixed.csv",
        table(("job_id", "epoch", "env_index", *EPISODES), validation),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("baseline", "pilot", "training"))
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    args = ap.parse_args()
    if args.kind == "baseline":
        if len(args.jobs) != 1:
            raise ValueError("provide the exact-resume job")
        data = origins(args.folder, args.jobs[0])
        export(args.output / "baseline.json", data)
        for r in data["parents"]:
            print(
                r["baseline"]["train_seed"],
                r["window"]["status"],
                r["window"]["slopes"],
            )
    else:
        write_training(args.output, args.folder, args.jobs, args.kind)


if __name__ == "__main__":
    main()
