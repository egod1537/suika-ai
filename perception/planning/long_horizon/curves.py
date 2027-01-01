"""Analyze measured checkpoint panels, explicitly qualifying the time and sample budgets."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json

from .detect import detect, make_point
from .protocol import panel, read_protocol
from .statistics import describe, paired_games

AXES = (
    "added_decisions",
    "total_decisions",
    "added_drops",
    "total_drops",
    "added_ticks",
    "total_ticks",
    "elapsed_s",
    "total_wall_s",
)
OUTCOMES = (
    "mean",
    "median",
    "p10",
    "p90",
    "mean_drops",
    "first",
    "top",
    "clear_per_1000",
)
PANEL_COLUMNS = (
    "score",
    "drops",
    "ticks",
    "number_removed",
    "watermelon",
    "termination_reason",
    "illegal",
    "seed",
)


def read(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(r) for r in path.read_bytes().splitlines() if r]


def common_budget(traces, axis):
    """The last observed value extends only until the next actual observation."""
    if axis not in AXES or not traces:
        raise ValueError("axis or comparison")
    times = [np.asarray([q[axis] for q in run], float) for run in traces]
    if any(
        not len(ts) or not np.isfinite(ts).all() or (np.diff(ts) < 0).any()
        for ts in times
    ):
        raise ValueError("non-monotone or missing axis")
    start = max(ts[0] for ts in times)
    end = min(ts[-1] for ts in times)
    if end < start:
        return None
    rows = []
    for run, ts in zip(traces, times, strict=True):
        observed = run[int(np.searchsorted(ts, end, side="right")) - 1]
        width = np.maximum(0, np.minimum(ts[1:], end) - np.maximum(ts[:-1], start))
        auc = {}
        if end > start:
            if not np.isclose(width.sum(), end - start):
                raise ValueError("incomplete common support")
            for k in OUTCOMES:
                y = [q.get(k) for q, w in zip(run[:-1], width, strict=True) if w > 0]
                if all(v is not None for v in y):
                    auc[k] = float(width[width > 0] @ np.array(y) / (end - start))
        rows.append(
            dict(
                epoch=observed["epoch"],
                at=observed[axis],
                lag=float(end - observed[axis]),
                checkpoint=observed.get("checkpoint"),
                outcome={k: observed.get(k) for k in OUTCOMES},
                normalized_auc=auc or None,
            )
        )
    return dict(
        axis=axis,
        first=float(start),
        last=float(end),
        runs=rows,
        interpolation="previous",
    )


def time_to_target(rows, efficiency):
    if not rows:
        raise ValueError("no observations")
    result = {}
    for metric, threshold in (
        ("mean", efficiency["score"]),
        ("first", efficiency["first_clear"]),
    ):
        index = next((i for i, r in enumerate(rows) if r[metric] >= threshold), None)
        curr = rows[-1] if index is None else rows[index]
        previous = rows[index - 1] if index else None
        result[metric] = dict(
            threshold=threshold,
            observed=index is not None,
            at={k: curr[k] for k in AXES},
            epoch=curr["epoch"],
            previous={k: previous[k] for k in AXES} if previous else None,
        )
    return result


def profile(path):
    guard = read_lines(path / "guard_history.jsonl")
    telemetry = (
        read_lines(path / "resource.jsonl")
        if (path / "resource.jsonl").exists()
        else []
    )

    def peak(k, fn=max):
        return fn(
            (q[k] for q in telemetry if isinstance(q.get(k), (float, int))),
            default=None,
        )

    return dict(
        wall_s=sum(q["elapsed"] for q in guard),
        attempts=len(guard),
        reasons=[q["reason"] for q in guard],
        killed=any(q["killed"] for q in guard),
        samples=len(telemetry),
        peak_rss_bytes=peak("max_rss"),
        peak_pressure=peak("pressure"),
        peak_swap_delta=peak("swap_delta"),
        free_disk_min_bytes=peak("disk", min),
        temperature=None,
        peak_driver_bytes=peak("driver_allocated_memory"),
    )


def identity(path):
    rec = read(path / "evidence.json")
    if rec["job"] != path.name:
        raise ValueError("job identity")
    for key in (
        "result.json",
        "manifest.json",
        "guard_history.jsonl",
        "run_manifest.json",
        "resource.jsonl",
    ):
        if key in rec["files"] and digest(path / key) != rec["files"][key]:
            raise ValueError("changed job record")
    manifest = read(path / "manifest.json")
    if (
        manifest["request"]["job_id"] != path.name
        or manifest["git"] != rec["git"]
        or manifest["config_hash"] != rec["config_hash"]
        or manifest["request"]["seed"] != rec["seed"]
    ):
        raise ValueError("metadata mismatch")
    return rec, manifest["resolved"]


def load_segment(path):
    receipt, study = identity(path)
    job = path.name
    meta = read(path / "run_manifest.json")
    idx = path / "checkpoint_index.json"
    design = meta["design"]
    p = read_protocol()
    if (
        meta["stop_reason"] != "completed"
        or design != study["design"]
        or p != design["protocol"]
        or meta["job_id"] != job
        or meta["dirty_flag"]
        or meta["checkpoint_index_hash"] != digest(idx)
        or digest(idx) != receipt["files"][idx.name]
        or meta["fixed_panel"] != panel(p, "val")
        or meta["actor_sha256"] != receipt["artifacts"]["actor"]["sha256"]
    ):
        raise ValueError("unsealed or changed comparison")
    rows = read(idx)["checkpoints"]
    if (
        not rows
        or rows[-1]["epoch"] != design["end_epoch"]
        or rows[0]["epoch"] != design["begin_epoch"]
        or receipt["artifacts"]["latest"]["sha256"] != rows[-1]["sha256"]
    ):
        raise ValueError("missing final checkpoint")
    observations = []
    games = {}
    initial_actions = None
    for r in rows:
        if (
            not r["valid"]
            or r["job_id"] != job
            or r["train_seed"] != receipt["seed"]
            or r["added_decisions"] != r["epoch"] * p["decision_batch"]
        ):
            raise ValueError("invalid checkpoint")
        if not r["validation"]:
            continue
        epoch = r["epoch"]
        f = path / f"val-{epoch:04d}.json"
        if digest(f) != r["panel_sha"] or receipt["files"][f.name] != r["panel_sha"]:
            raise ValueError("changed validation file")
        raw = read(f)
        if [g["seed"] for g in raw] != meta["fixed_panel"] or any(
            g["model_version"] != r["checkpoint"] for g in raw
        ):
            raise ValueError("swapped policy or panel")
        panel_rows = [{k: g[k] for k in PANEL_COLUMNS} for g in raw]
        if epoch == 0:
            initial_actions = digest_obj(
                [{k: g[k] for k in ("seed", "actions", "durations")} for g in raw]
            )
        outcome = describe(panel_rows)
        if any(not np.isclose(outcome[k], r[k]) for k in OUTCOMES):
            raise ValueError("reported metric drift")
        games[epoch] = panel_rows
        observations.append(r)
    if (
        not observations
        or observations[-1]["panel_sha"] != receipt["artifacts"]["scores"]["sha256"]
    ):
        raise ValueError("wrong selection")
    return dict(
        receipt=receipt,
        study=study,
        meta=meta,
        rows=observations,
        games=games,
        initial_actions=initial_actions,
        cost=profile(path),
    )


def training(path):
    seg = load_segment(path)
    meta = seg["meta"]
    d = meta["design"]
    p = d["protocol"]
    rows = seg["rows"]
    games = seg["games"]
    costs = [seg["cost"]]
    jobs = [path.name]
    if d["begin_epoch"]:
        prev = meta["initialization"]["previous"]
        earlier = load_segment(path.parent / prev["job"])
        if (
            earlier["receipt"]["artifacts"]["latest"]["sha256"] != prev["sha256"]
            or earlier["meta"]["checkpoint_index_hash"] != prev["index_sha256"]
            or earlier["meta"]["contract"] != meta["contract"]
            or earlier["meta"]["train_seed"] != meta["train_seed"]
            or earlier["meta"]["design"]["arm"] != d["arm"]
            or set(earlier["games"]) & set(games)
        ):
            raise ValueError("incompatible continuation")
        rows = earlier["rows"] + rows
        games = earlier["games"] | games
        costs.insert(0, earlier["cost"])
        jobs.insert(0, prev["job"])
    if [q["epoch"] for q in rows] != d["checkpoints"]:
        raise ValueError("missing checkpoint")
    points = [
        make_point(
            path.name,
            r["epoch"],
            r["added_decisions"],
            games[r["epoch"]],
            meta["contract"],
        )
        for r in rows
    ]
    events = detect(points, p, schedule=d["checkpoints"])
    reported = read_lines(path / "change_points.jsonl")
    if [(r["epoch"], r["status"]) for r in reported] != [
        (r["epoch"], r["status"]) for r in events
    ]:
        raise ValueError("phase transition disagreement")
    pre = meta["initialization"].get("pretrain", {})
    return dict(
        job=path.name,
        jobs=jobs,
        config=seg["receipt"]["config"],
        arm=d["arm"],
        phase=d["stage"],
        train_seed=meta["train_seed"],
        reward=meta["strategy"]["arm"],
        scale=meta["strategy"]["config"]["potential_scale"]
        if meta["strategy"]["reward_mode"] in ("potential", "strategy_only")
        else 0.0,
        parent=pre,
        initial_actor=meta["initialization"]["actor_hash"],
        actor=seg["receipt"]["artifacts"]["actor"],
        mode=meta["initialization"]["mode"],
        params=meta["trainer"],
        profile=meta["env_profile"],
        contract=meta["contract"],
        events=events,
        efficiency=time_to_target(rows, p["efficiency"]),
        cost=costs,
        wall_s=sum(c["wall_s"] for c in costs),
        counters=meta["counters"],
        rows=rows,
        panels=games,
    )


def align(runs):
    if not runs:
        raise ValueError("no runs")
    return {k: common_budget([r["rows"] for r in runs], k) for k in AXES}


def score_contrast(reference, alternative, *, epoch_a=None, epoch_b=None):
    def group(runs, epoch):
        out = {}
        for r in runs:
            seed = r["train_seed"]
            if seed in out:
                raise ValueError("duplicate training replicate")
            k = r["rows"][-1]["epoch"] if epoch is None else epoch
            out[seed] = r["panels"][k]
        return out

    if len({r["profile"] for r in reference + alternative}) != 1:
        raise ValueError("incompatible game dynamics")
    a, b = group(reference, epoch_a), group(alternative, epoch_b)
    return {
        metric: paired_games(a, b, metric)
        for metric in ("score", "drops", "ticks", "number_removed")
    }


def pilot_table(runs):
    if (
        not runs
        or len({r["train_seed"] for r in runs}) != 1
        or not all(r["phase"] == 1 for r in runs)
    ):
        raise ValueError("only matched P1 runs")
    aligned = align(runs)
    out = []
    for i, r in enumerate(runs):
        final = r["rows"][-1]
        common = aligned["elapsed_s"]["runs"][i]
        out.append(
            dict(
                job=r["job"],
                config=r["config"],
                arm=r["arm"],
                init=r["mode"],
                seed=r["train_seed"],
                at_common_time=common["outcome"]["mean"],
                common_s=aligned["elapsed_s"]["last"],
                observed_at_s=common["at"],
                auc_score=common["normalized_auc"]["mean"],
                start=r["rows"][0]["mean"],
                wall_s=r["wall_s"],
                training_top=r["counters"]["top_tier_games"],
                training_clear=r["counters"]["total_removals"],
                **{
                    k: final[k]
                    for k in (
                        *OUTCOMES,
                        "entropy_normalized",
                        "kl",
                        "explained_variance",
                        "latency_p95_ms",
                        "critic_loss",
                        "shaping_abs_p95",
                    )
                },
            )
        )
    return sorted(
        out, key=lambda r: (-r["mean"], -r["p10"], -r["mean_drops"], r["arm"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    parser.add_argument("--name", default="campaign")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    runs = [training(args.folder / j) for j in args.jobs]
    result = dict(runs=runs, alignment=align(runs))
    if args.pilot:
        result["pilots"] = pilot_table(runs)
        for r in result["pilots"]:
            print(
                r["config"],
                r["seed"],
                r["mean"],
                r["p10"],
                round(r["wall_s"], 1),
                round(r["kl"], 4),
                r["training_clear"],
            )
    write_json(args.folder.parent / ("curves-" + args.name + ".json"), result)
