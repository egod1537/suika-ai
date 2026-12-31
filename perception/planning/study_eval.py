"""Job-owned Classic measurement. Only explicit public tensors reach the policy."""

import time

import numpy as np

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json

from .cycles import Cycles, geometry, world_objects
from .fruit_ledger import FruitLedger, current_type
from .parallel import bounded, workers
from .state import InvalidPhysics, Profile, seed_for
from .study_stats import summarize


def check_env(env, settings):
    p = Profile.of(env, CLASSIC, classic=True)
    if (
        p.hz != settings["hz"]
        or p.max_turns != settings["max_drops"]
        or p.actions != settings["drop_positions"]
    ):
        raise ValueError("study environment mismatch")
    return p


def decision(
    actor, batch, device="cpu", *, armed=False, successive=0, noise=None, motion=None
):
    import torch

    from .policy import distribution, pack, tensor_inputs

    with torch.inference_mode():
        b = pack(batch, observable=True)
        if noise is not None:
            b = noise(b)
        if hasattr(actor.spec, "wait_ticks"):
            from .public_state import visible

            b = visible(
                b, actor.spec, armed=armed, successive=successive, motion=motion
            )
        inputs = tensor_inputs(b, device)
        prob = distribution(actor(inputs), inputs["action_mask"])[0]
        return prob.argmax(-1).cpu().numpy()


def play(args, *, actor=None, pulse=lambda *_: None, noise=None):
    # Spawned search workers create no model and own exactly one environment.
    from merge_sim import Simulator

    study, idx, model, deadline, *dest = args
    experiment = study["experiment"]
    teaching = experiment["kind"] == "teacher"
    if (
        len(dest) != int(teaching)
        or teaching
        and (experiment["split"] != "teacher" or actor is not None)
    ):
        raise ValueError("teacher path must be scoped to its own generation")
    config = study["env"]
    split = study["experiment"]["split"]
    env = Simulator(CLASSIC)
    p = check_env(env, config)
    game_seed = seed_for("nm-game", split, study["seeds"][split], idx)
    ob, _ = env.reset(game_seed)
    started = time.monotonic()
    deadline = min(deadline, started + config["max_time_per_episode_s"])
    ledger = Cycles(idx, model, p, config)
    inventory = FruitLedger(p)
    searcher = None
    if actor is None:
        from .study_search import Planner

        searcher = Planner(study, idx)
    if teaching:
        from .teacher_data import Episode, training_observation

        recorder = Episode(p, experiment)
    row = dict(
        episode=idx,
        split=split,
        seed=game_seed,
        model_version=model,
        score=0,
        drops=0,
        ticks=0,
        decisions=0,
        latency_ms=[],
        durations=[],
        actions=[],
        waits=[],
        illegal=0,
        termination_reason=None,
        simulator_reason=None,
        max_tier=-1,
        watermelon=False,
        min_clearance=None,
        merges_in_wait=0,
        wait_score=0,
    )
    reason = None
    measure = actor is not None and getattr(actor.spec, "feature_set", None) in (
        "F2",
        "F3",
    )
    if measure:
        if (
            noise is not None
            or study["model"]["observation"] != "oracle"
            or config["hold_mode"] != "fixed_drop"
        ):
            raise ValueError("motion oracle evaluation only")
        from .study_rollout import oracle_motion
    labels = []
    successive = 0
    if noise is not None:
        noise.reset(seed_for("nm-sensor", split, study["seeds"][split], idx))
    while not reason:
        i = row["decisions"]
        if time.monotonic() >= deadline:
            reason = "evaluation_budget"
            break
        pulse(idx, i)
        start = time.perf_counter()
        if searcher is not None:
            action = searcher(env, p, i, deadline)
            if action is None:
                reason = "evaluation_budget"
                break
        else:
            batch = {k: np.expand_dims(v, 0) for k, v in ob.items()}
            action = int(
                decision(
                    actor,
                    batch,
                    armed=row["drops"] > 0,
                    successive=successive,
                    noise=noise,
                    motion=oracle_motion([labels], batch["object_mask"])
                    if measure
                    else None,
                )[0]
            )
        row["latency_ms"].append((time.perf_counter() - start) * 1000.0)
        from .intervals import legal_mask

        legal = legal_mask(ob["action_mask"], config, row["drops"], successive)
        if not 0 <= action < len(legal) or not legal[action] or not env.can_drop():
            row["illegal"] += 1
            reason = "error"
            break
        curr = current_type(ob, p)
        if teaching:
            public = training_observation(ob)
        if action < p.actions:
            successive = 0
            hold = (
                config["fixed_hold_ticks"] if config["hold_mode"] == "fixed_drop" else 0
            )
            ob, reward, term, trunc, info = env.step_classic_interval(
                drop_bin=action, hold_ticks=hold, training_labels=measure
            )
            if measure:
                labels = info.get("training_motion", [])
        else:
            ticks = config["wait_ticks"][action - p.actions]
            ob, reward, term, trunc, info = env.step_classic_interval(wait_ticks=ticks)
            row["waits"].append(ticks)
            row["merges_in_wait"] += len(info["merge_events"])
            row["wait_score"] += int(reward)
            successive += 1
        if info["error"]:
            reason = "error"
            row["simulator_reason"] = str(info["termination_reason"])
            break
        if (
            info["score"] - row["score"] != reward
            or info["total_physics_ticks"] - row["ticks"] != info["physics_ticks"]
        ):
            raise ValueError("transition accounting drift")
        ledger.step(info, i + 1)
        row["max_tier"] = max(row["max_tier"], curr, ledger.highest)
        row["watermelon"] |= row["max_tier"] == p.K - 1
        if teaching:
            recorder.append(
                public,
                searcher.root_targets,
                action,
                row["score"],
                int(reward),
                term,
                trunc,
            )
        row["actions"].append(action)
        row["durations"].append(info["physics_ticks"])
        row.update(
            score=info["score"],
            drops=info["turn"],
            ticks=info["total_physics_ticks"],
            decisions=i + 1,
        )
        obj = world_objects(ob, p)
        inventory.step(curr if action < p.actions else None, info, obj)
        if len(obj):
            clearance = config["danger_line"] - float(
                (obj[:, 1] + np.asarray(p.radii)[obj[:, 2].astype(int)]).max()
            )
            row["min_clearance"] = (
                min(row["min_clearance"], clearance)
                if row["min_clearance"] is not None
                else clearance
            )
        if term or trunc:
            row["simulator_reason"] = str(info["termination_reason"])
        if term:
            reason = "gameover"
        elif trunc or row["drops"] >= config["max_drops"]:
            reason = "drop_limit"
        elif row["ticks"] >= config["tick_limit_eval"]:
            reason = "tick_limit"
        elif row["decisions"] >= config["decision_limit_eval"]:
            reason = "decision_limit"
    if teaching and reason in (
        "gameover",
        "drop_limit",
        "decision_limit",
        "tick_limit",
    ):
        cut = reason != "gameover"
        recorder.rows[-1]["truncated"] = cut
        row["shard"] = recorder.seal(
            dest[0],
            dict(
                error=False,
                terminal=not cut,
                truncated=cut,
                reason=reason,
                score=row["score"],
                seed=game_seed,
                episode=idx,
            ),
        )
    if noise is not None:
        row["sensor"] = noise.counts.copy()
    if searcher:
        row.update(
            simulations=searcher.sims,
            sim_ticks=searcher.ticks,
            restore_ms=searcher.restore_ms,
            mean_depth=searcher.depth / row["decisions"] if row["decisions"] else None,
        )
    count = len(ledger.rows)
    ledger.finish(
        row["ticks"],
        row["drops"],
        row["decisions"],
        "gameover" if reason == "gameover" else "censored",
    )
    row.update(
        runtime_s=time.monotonic() - started,
        termination_reason=reason,
        number_removed=count,
        inventory=inventory.report(count),
        first_cycle_success=count > 0,
        cycles=ledger.rows,
        merges=ledger.merges,
        final_geometry=geometry(world_objects(ob, p), p, config),
    )
    return row


def evaluate(c, study, model, n, actor=None, noise=None):
    start = time.monotonic()
    deadline = (
        c.started + c.req.limits.max_wall_seconds - study["env"]["eval_grace_seconds"]
    )
    rows = []

    def pulse(*args):
        if c.stopping():
            raise InterruptedError("evaluation stopped")
        c.progress(
            "benchmark",
            len(rows),
            n,
            "games",
            decisions=sum(x["decisions"] for x in rows),
            latest_score=rows[-1]["score"] if rows else None,
        )

    teaching = study["experiment"]["kind"] == "teacher"
    if teaching:
        (c.path / "shards").mkdir(mode=0o700)
    tasks = [
        (study, i, model, deadline, *((c.path,) if teaching else ())) for i in range(n)
    ]

    def save(row):
        rows.append(row)
        write_json(c.path / "scores.json", sorted(rows, key=lambda r: r["episode"]))
        if row["illegal"] or row["termination_reason"] == "error":
            raise InvalidPhysics("unusable episode, see scores.json")

    if actor is not None:
        for task in tasks:
            save(play(task, actor=actor, pulse=pulse, noise=noise))
    else:
        size = c.req.resources.cpu_workers
        with workers(size, force=True) as pool:
            for row in bounded(
                pool, play, tasks, size, pulse=pulse, stopping=c.stopping
            ):
                save(row)
    if c.stopping():
        raise InterruptedError
    if len(rows) != n:
        raise ValueError("partial batch")
    c.output("scores", "scores.json")
    summary = summarize(rows, time.monotonic() - start, study["experiment"]["split"])
    if teaching:
        from merge_sim import Simulator

        from .teacher_data import seal

        if any("shard" not in r for r in rows):
            raise ValueError("incomplete teacher coverage")
        summary.update(
            seal(
                c,
                check_env(Simulator(CLASSIC), study["env"]),
                sorted(rows, key=lambda r: r["episode"]),
            )
        )
    if noise is not None:
        summary["sensor"] = {k: sum(r["sensor"][k] for r in rows) for k in noise.counts}
        summary["unsupported_noise_types"] = noise.unseen
        summary["noise_sha256"] = digest(c.input("dataset"))
    return summary | dict(
        model=model,
        observation="noisy_oracle" if noise is not None else "oracle",
        action_mode=study["env"]["hold_mode"],
    )


def speed(c, actor):
    from merge_sim import BatchSimulator

    study = c.options["study"]
    r = study["resources"]
    results = []
    signatures = {}
    for w in r["speed_workers"]:
        if w > c.req.resources.cpu_workers:
            raise ValueError("worker budget")
        for size in r["speed_batches"]:
            for rep in range(r["speed_repeats"]):
                sim = BatchSimulator(size, str(CLASSIC), workers=w, auto_reset=True)
                ob, _ = sim.reset(
                    [seed_for("nm-batch", c.req.seed, rep, i) for i in range(size)]
                )
                inference, physics, ticks = 0.0, 0.0, 0
                for i in range(-r["speed_warmup"], r["speed_steps"]):
                    if c.stopping():
                        raise InterruptedError
                    c.progress(
                        "sweep",
                        len(results),
                        c.req.limits.max_episodes,
                        "batches",
                        workers=w,
                        worlds=size,
                    )
                    before = time.perf_counter()
                    actions = decision(actor, ob)
                    t = time.perf_counter()
                    ob, _, _, _, info = sim.step_classic_interval(
                        [(int(a), None) for a in actions],
                        hold_ticks=study["env"]["fixed_hold_ticks"],
                    )
                    end = time.perf_counter()
                    if any(x["error"] for x in info):
                        raise InvalidPhysics("speed benchmark")
                    if i >= 0:
                        inference += t - before
                        physics += end - t
                        ticks += sum(x["physics_ticks"] for x in info)
                hashes = sim.state_hashes()
                if hashes != signatures.setdefault((size, rep), hashes):
                    raise ValueError("worker divergence")
                total = inference + physics
                results.append(
                    dict(
                        workers=w,
                        batch=size,
                        repeat=rep,
                        decisions_s=size * r["speed_steps"] / total,
                        ticks_s=ticks / total,
                        ticks=ticks,
                        actor_s=inference,
                        physics_s=physics,
                        measured_s=total,
                    )
                )
                del sim

    def avg(w, n):
        return float(
            np.mean(
                [
                    i["decisions_s"]
                    for i in results
                    if i["workers"] == w and i["batch"] == n
                ]
            )
        )

    settings = [
        (avg(w, b), w, b) for w in r["speed_workers"] for b in r["speed_batches"]
    ]
    rate, w, b = max(settings)
    write_json(c.path / "speed.json", results)
    c.output("profile", "speed.json")
    return dict(
        best_workers=w,
        best_batch=b,
        decisions_s=rate,
        device="cpu",
        equal_hashes=True,
        measurements=len(results),
    )


def measure(c):
    study = c.options["study"]
    kind = study["experiment"]["kind"]
    if kind == "actor" and study["experiment"]["split"] != "val":
        from experiment_runtime.freeze import verify

        verify(c)
    if kind in ("search", "teacher"):
        return evaluate(c, study, c.req.config_id, c.req.limits.max_episodes)
    import torch

    from .policy import load_actor
    from .rollout import spec_for

    torch.set_num_threads(1)
    path = c.input("checkpoint")
    actor = load_actor(path, digest(path))
    if not actor.spec.x_bounds or (
        not hasattr(actor.spec, "wait_ticks")
        and actor.spec != spec_for(actor.spec.head)
    ):
        raise ValueError("actor incompatible with Classic 512")
    if kind == "speed":
        return speed(c, actor)
    from .study_policy import policy_for

    if policy_for(study) != actor.spec:
        raise ValueError("actor does not match configured study")
    sensor = None
    if study["model"]["observation"] == "noisy_oracle":
        from .noise import MeasuredNoise

        sensor = MeasuredNoise(c.input("dataset"), actor.spec)
    elif study["model"]["observation"] != "oracle":
        raise ValueError("invalid simulator measurement")
    return evaluate(
        c, study, c.req.checkpoint_id, c.req.limits.max_episodes, actor, sensor
    )


def validation(c, study, actor, version, pulse):
    """Use exactly the same frozen games for every policy variant and actor seed."""
    start = time.monotonic()
    n = study["experiment"]["val_games"]
    deadline = (
        c.started + c.req.limits.max_wall_seconds - study["env"]["eval_grace_seconds"]
    )
    rows = []
    for i in range(n):
        rows.append(
            play(
                (study, i, f"{c.req.job_id}-{version}", deadline),
                actor=actor,
                pulse=pulse,
            )
        )
        if rows[-1]["termination_reason"] in (
            "error",
            "observation_failure",
            "evaluation_budget",
        ):
            write_json(c.path / "failed-validation.json", rows)
            if rows[-1]["termination_reason"] == "evaluation_budget":
                raise InterruptedError("validation budget")
            raise InvalidPhysics("validation failure")
    summary = summarize(rows, time.monotonic() - start, "val")
    write_json(c.path / f"val-{version:04d}.json", rows)
    return rows, summary | dict(
        errors=n - summary["scored_n"],
        score_mean=summary["mean_score"],
        decision_p95_ms=summary["p95_ms"],
        epoch=version,
        observation="oracle",
        action_mode=study["env"]["hold_mode"],
    )
