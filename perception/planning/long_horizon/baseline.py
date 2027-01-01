"""Supervised P0. Verify the frozen validation panel before using any PPO parent."""

import json
import subprocess
import time

import numpy as np
import psutil

from experiment_runtime.paths import ROOT, clean, confined
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.evaluation import actor_copy
from planning.policy import ActorCritic
from planning.rollout import Worlds, collect
from planning.spatial.batch import extract
from planning.spatial.futures import opening
from planning.study_eval import validation
from planning.study_policy import policy_for
from planning.train_utils import initialize

from .checkpoint_fork import model_hash, parent


def scale_check(c, study, model, state):
    """Same four rollout RNG streams and starting states for each worker count."""
    rows = []
    target = None
    for workers in (1, 2, 4):
        if workers > c.req.resources.cpu_workers:
            continue
        initialize(131371, "cpu")
        ppo = study["ppo"]
        n = ppo["envs"]
        w = Worlds(n, workers, 131371, spec=model.spec, study=study)
        elapsed = ticks = drops = decisions = 0
        latencies = []
        for epoch in range(4):
            if c.stopping():
                raise InterruptedError
            c.progress(
                "worker-measurement", epoch, 4, "rollouts", workers=workers, force=True
            )
            start = time.perf_counter()
            batch = collect(w, model, ppo["horizon"], epoch, state["arguments"])
            dt = time.perf_counter() - start
            if epoch:
                elapsed += dt
                ticks += batch.metrics["physics_ticks"]
                drops += batch.metrics["drops"]
                decisions += batch.raw["actions"].size
                for i in range(0, len(batch.inputs["objects"]), n):
                    part = {k: v[i : i + n] for k, v in batch.inputs.items()}
                    t = time.perf_counter()
                    extract(
                        part,
                        w.accounting.profile,
                        study["env"]["danger_line"],
                        native=True,
                    )
                    latencies.append((time.perf_counter() - t) * 1000 / n)
        signature = (w.env.state_hashes(), ticks, drops)
        if target is not None and signature != target:
            raise ValueError("worker count changed trajectories")
        target = signature
        rows.append(
            dict(
                workers=workers,
                threads=1,
                decisions=decisions,
                seconds=elapsed,
                decisions_s=decisions / elapsed,
                drops_s=drops / elapsed,
                ticks_s=ticks / elapsed,
                eval_ms_per_state_p50=float(np.median(latencies)),
                eval_ms_per_state_p95=float(np.quantile(latencies, 0.95)),
                eval_fraction=sum(latencies) * n / 1000 / elapsed,
                rss=psutil.Process().memory_info().rss,
                available=psutil.virtual_memory().available,
            )
        )
    return rows


def rare_cohort(c, study):
    path = confined(ROOT, "maintenance/spatial-top-histories.json")
    if digest(path) != study["rare_history"]:
        raise ValueError("changed rare source")
    games = json.loads(path.read_bytes())
    output = []
    for i, item in enumerate(games):
        c.progress("high-stage-replay", i, len(games), "games")
        if c.stopping():
            raise InterruptedError
        frames, prefix = opening(item["seed"], "history", c.path, item["actions"])
        top = next((j for j, x in enumerate(frames) if x["max_kind"] == 10), None)
        if top is None:
            continue
        for j, phase in ((top, "top"), ((len(frames) + top) // 2, "after_top")):
            row = frames[j]
            output.append(
                dict(
                    **row,
                    episode_seed=item["seed"],
                    source="history",
                    phase=phase,
                    prefix=prefix[: row["turn"]],
                    origin_job=item["job"],
                    origin_sha=item["source"],
                    index=len(output),
                    split="diagnostic",
                )
            )
    write_json(c.path / "high-stage.json", output)
    c.output("high-stage", "high-stage.json")
    return dict(attempted=len(games), episodes=len(output) // 2, states=len(output))


def baseline(c):
    study = c.options["study"]
    initialize(c.req.seed, "cpu")
    spec = policy_for(study)
    prior = c.input("checkpoint")
    run = prior.parent
    before = digest(prior)
    state = parent(c, spec, study)
    model = ActorCritic(spec)
    model.load_state_dict(state["model"])
    model.eval()
    original = json.loads((run / "manifest.json").read_bytes())
    current = json.loads((c.path / "manifest.json").read_bytes())
    if (
        original["environment_sha256"] != digest(CLASSIC)
        or original["resolved"]["env"] != study["env"]
    ):
        raise ValueError("P0 comparison needs identical physics and caps")
    counters = state["extra"]["counters"]
    epochs = [
        json.loads(line) for line in (run / "epochs.jsonl").read_bytes().splitlines()
    ]
    last = epochs[-1]
    if last["decisions"] != counters["decisions"] or last["epoch"] != state["epoch"]:
        raise ValueError("incomplete log")

    def pulse(*_):
        if c.stopping():
            raise InterruptedError
        c.progress("s0-validation", 0, 24, "games")

    rows, result = validation(c, study, actor_copy(model), state["epoch"], pulse)
    window = []
    panel = [r["seed"] for r in rows]
    for f in sorted(run.glob("val-*.json")):
        historical = json.loads(f.read_bytes())
        k = int(f.stem[4:])
        if [r["seed"] for r in historical] != panel:
            raise ValueError("inconsistent historical panel")
        window.append(
            dict(
                epoch=k,
                decisions=epochs[k - 1]["decisions"],
                file_sha=digest(f),
                games=[
                    {
                        key: r[key]
                        for key in (
                            "seed",
                            "score",
                            "drops",
                            "ticks",
                            "termination_reason",
                            "number_removed",
                            "watermelon",
                        )
                    }
                    for r in historical
                ],
            )
        )
        if k == state["epoch"]:
            for a, b in zip(rows, historical, strict=True):
                for key in (
                    "seed",
                    "score",
                    "drops",
                    "ticks",
                    "actions",
                    "number_removed",
                    "termination_reason",
                ):
                    if a[key] != b[key]:
                        raise ValueError(f"failed reproduction: {a['episode']} {key}")
    if not window or window[-1]["epoch"] != state["epoch"]:
        raise ValueError("missing S0 validation")
    c.output("reproduction", f"val-{state['epoch']:04d}.json")
    cfg = state["arguments"]
    restored = Worlds(
        cfg["envs"], 1, c.req.seed, state["extra"]["worlds"], spec=spec, study=study
    )
    assert restored.env.state_hashes() == state["extra"]["worlds"]["hashes"]
    del restored
    stats = scale_check(c, study, model, state)
    rare = rare_cohort(c, study) if "rare_history" in study else None
    resources = [
        json.loads(line) for line in (run / "resource.jsonl").read_bytes().splitlines()
    ]
    summary = {}
    for name in (
        "rss_tree",
        "driver_allocated_memory",
        "current_allocated_memory",
        "pressure",
        "ram_available",
    ):
        data = [item[name] for item in resources if item.get(name) is not None]
        summary[name] = dict(min=min(data), max=max(data)) if data else None
    seconds = state["seconds"]
    if before != digest(prior):
        raise ValueError("mutated source")
    report = dict(
        schema="long-horizon-baseline-v1",
        pin=study["s0"],
        source_git=original["git"],
        analysis_git=c.req.git_commit,
        branch=subprocess.check_output(
            ["git", "branch", "--show-current"], text=True
        ).strip()
        or "detached",
        dirty=not clean(),
        native=current["native"],
        source_native=original["native"],
        source_lock=original["lock_sha256"],
        source_config=original["config_hash"],
        profile=json.loads(CLASSIC.read_bytes()),
        profile_sha=digest(CLASSIC),
        architecture=state["identity"]["spec"],
        actor_hash=model_hash(model),
        model_hash=model_hash(model, actor=False),
        parameters=sum(t.numel() for t in model.parameters()),
        action_mask="observable can_drop + legal simulator check",
        normalization="board XY, velocity/reference, public type one-hot, unavailable timers masked",
        algorithm="PPO",
        optimizer="AdamW",
        scheduler="linear warmup then cosine, multiplier floor 0.1, optimizer update unit",
        final_lr=last["lr"],
        reward_clip=None,
        normalizer="constant score scale",
        trainer=cfg,
        train_seed=c.req.seed,
        counters=counters,
        rollouts=state["epoch"],
        updates=state["step"],
        wall_s=seconds,
        decisions_s=counters["decisions"] / seconds,
        drops_s=counters["total_drops"] / seconds,
        ticks_s=counters["total_ticks"] / seconds,
        resources=summary,
        temperature=None,
        resume=dict(
            fields=sorted(state),
            rng=sorted(state["rng"]),
            worlds_verified=cfg["envs"],
            env="action journal replay and state hashes",
            rollout_buffer="closed update, discarded",
            mps_bit_exact=None,
        ),
        history=window,
        validation_reproduced=len(panel),
        timings=stats,
        rare=rare,
    )
    write_json(c.path / "baseline_manifest.json", report)
    c.output("baseline", "baseline_manifest.json")
    return dict(
        reproduced=len(panel),
        epoch=state["epoch"],
        mean=result["mean_score"],
        previous_points=len(window),
        worlds_verified=cfg["envs"],
        timings=stats,
        rare=rare,
    )
