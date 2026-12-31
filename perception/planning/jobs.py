import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np

from experiment_runtime.worker import read
from perception.data.schemas import write_json

from .baselines import baseline
from .metrics import summary
from .parallel import bounded, root_search, workers
from .search import Options, choose, root_view, search
from .state import (
    CONFIG,
    InvalidPhysics,
    Profile,
    environment,
    public_board,
    seed_for,
    step,
)


def fixed(batch):
    i, seed = batch
    env = environment()
    env.reset(seed + i)
    ticks = 0
    for k in range(14):
        _, _, _, _, info = step(env, (i + 11 * k) % env.schema()["actions"])
        ticks += info["physics_ticks"]
    return env.state_hash(), ticks


def sweep(c):
    from merge_sim import BatchSimulator

    w = c.req.resources.cpu_workers
    seed = c.req.seed
    n = 32
    times = {}
    signatures = []
    for mode in ("serial", "native", "threads", "processes"):
        c.progress(mode, len(times), 4, "modes")
        if c.stopping():
            raise InterruptedError
        start = time.perf_counter()
        todo = [(i, seed) for i in range(n)]
        if mode == "native":
            env = BatchSimulator(n, str(CONFIG), workers=w)
            env.reset([seed + i for i in range(n)])
            ticks = 0
            for k in range(14):
                *_, info = env.step(
                    [(i + 11 * k) % env.schema()["actions"] for i in range(n)]
                )
                ticks += sum(x["physics_ticks"] for x in info)
            hashes = sorted(env.state_hashes())
            del env
        else:
            if mode == "threads":
                with ThreadPoolExecutor(w) as pool:
                    rows = list(pool.map(fixed, todo))
            elif mode == "serial":
                rows = list(map(fixed, todo))
            else:
                with workers(w, force=True) as pool:
                    rows = list(bounded(pool, fixed, todo, w * 2))
            hashes = sorted(r[0] for r in rows)
            ticks = sum(r[1] for r in rows)
        dt = time.perf_counter() - start
        signatures.append((hashes, ticks))
        if signatures[0] != signatures[-1]:
            raise AssertionError("batch divergence")
        times[mode] = dict(
            seconds=dt, physics_ticks_s=ticks / dt, decisions_s=n * 14 / dt
        )
    return dict(
        workers=w,
        decisions=n * 14,
        ticks=ticks,
        timings=times,
        hashes_equal=True,
        native_speedup=times["serial"]["seconds"] / times["native"]["seconds"],
    )


def roots(c):
    w = c.req.resources.cpu_workers
    env = environment()
    p = Profile.of(env)
    env.reset(c.req.seed)
    for i in range(10):
        step(env, i * 13 % p.actions)
    rows = []
    with workers(w) as pool:
        for plan, budget, seconds in (
            ("warmup", 16, None),
            ("fixed", 64, None),
            ("fixed", 256, None),
            ("time", 4096, 0.35),
        ):
            for rep in range(1 if plan == "warmup" else 3):
                opt = Options(simulations=budget, horizon=4, rollout=1, width=16)
                result = root_search(
                    env,
                    p,
                    opt,
                    seed_for("root", c.req.seed, rep),
                    pool,
                    w,
                    seconds=seconds,
                )
                if plan == "fixed" and result["completed"] != budget:
                    raise AssertionError("incomplete fixed budget")
                if plan == "warmup":
                    continue
                fields = (
                    "nodes",
                    "ticks",
                    "completed",
                    "restore_ms",
                    "steps_ms",
                    "depth",
                    "latency_ms",
                    "ipc_ms",
                    "replay_ms",
                    "serialization_ms",
                    "wire_bytes",
                    "estimated_bytes",
                    "redundant_first_visits",
                )
                rows.append(
                    {k: result[k] for k in fields}
                    | dict(
                        kind=plan,
                        budget=budget,
                        seconds=seconds,
                        simulations_s=1000 * result["completed"] / result["latency_ms"],
                        action=choose(result) if result["completed"] else None,
                    )
                )
                c.progress(
                    "root_search",
                    len(rows),
                    9,
                    "trials",
                    nodes_s=1000 * result["nodes"] / result["latency_ms"],
                )
                if c.stopping():
                    raise InterruptedError
    return dict(
        workers=w,
        rows=rows,
        median_fixed_ms=float(
            np.median([r["latency_ms"] for r in rows if r["budget"] == 256])
        ),
        median_wall_simulations=float(
            np.median([r["completed"] for r in rows if r["kind"] == "time"])
        ),
    )


def play(task):
    idx, base, opt, directory = task
    method = opt["agent"]
    env = environment()
    profile = Profile.of(env)
    seed = seed_for("game", opt.get("suite", "validation"), base, idx)
    ob, _ = env.reset(seed)
    row = dict(
        seed=seed,
        episode=idx,
        score=0,
        terminal=False,
        truncated=False,
        error=False,
        game_ticks=0,
        length=0,
        reason=None,
        max_tier=False,
        latency=[],
        completed=0,
        nodes=0,
        invalid=0,
        ticks=0,
        restore_ms=0.0,
        steps_ms=0.0,
        inference_ms=0.0,
    )
    options = Options(
        simulations=opt["budget"],
        width=opt["width"],
        horizon=opt["horizon"],
        rollout=1,
        c=opt.get("c", 12.0),
        common_random=opt.get("common_random", False),
        prior=opt.get("prior", False),
        value=opt.get("value", False),
    )
    infer = None
    if options.value or options.prior:
        from .expert import predict

        infer = predict
    writer = None
    if opt.get("collect"):
        from .teacher_data import Episode

        writer = Episode(profile, opt)
        if method != "mcts":
            raise ValueError("MCTS teacher required")
    roots = []
    for turn in range(profile.max_turns):
        if (directory / "drain").exists() or (directory / "stop").exists():
            return None
        now = time.perf_counter()
        tree_seed = seed_for("planner", base, idx, turn)
        try:
            if method == "mcts":
                result = search(
                    env,
                    profile,
                    options,
                    tree_seed,
                    trace=idx < 2 and turn % 4 == 0,
                    infer=infer,
                )
                if not result["completed"]:
                    raise InvalidPhysics("no valid simulation")
                a = (
                    choose(
                        result,
                        opt["tau"],
                        np.random.default_rng(
                            seed_for("teacher-action", base, idx, turn)
                        ),
                    )
                    if writer is not None
                    else choose(result)
                )
                if idx < 2 and turn < 512:
                    roots.append(
                        root_view(
                            result,
                            turn,
                            row["game_ticks"],
                            row["score"],
                            a,
                            public_board(ob, profile),
                        )
                    )
                    if idx == 0 and (turn % 4 == 0 or turn == 1):
                        write_json(directory / "live.json", roots[-1])
            else:
                a, result = baseline(env, ob, profile, method, tree_seed, opt["width"])
            row["latency"].append((time.perf_counter() - now) * 1000)
            for key in (
                "completed",
                "nodes",
                "ticks",
                "invalid",
                "restore_ms",
                "steps_ms",
                "inference_ms",
            ):
                row[key] += result.get(key, 0)
            if not ob["action_mask"][a]:
                raise AssertionError("illegal selection")
            before = ob
            ob, r, term, trunc, info = step(env, a)
            if writer is not None:
                writer.append(before, result, a, row["score"], r, term, trunc)
            if info["score"] - row["score"] != r:
                raise AssertionError("reward differs")
        except InvalidPhysics as e:
            row.update(error=True, reason=str(e))
            break
        row.update(
            length=turn + 1,
            game_ticks=info["total_physics_ticks"],
            score=info["score"],
            terminal=term,
            truncated=trunc,
            reason=info["termination_reason"],
        )
        row["max_tier"] |= any(
            m.get("result_type") == profile.K - 1 for m in info["merge_events"]
        )
        if term or trunc:
            break
    if writer is not None:
        row["shard"] = writer.seal(directory, row)
    if roots:
        write_json(directory / f"roots-{idx}.json", roots)
    write_json(directory / "episodes" / f"{idx}.json", row)
    return row


def games(c):
    planned = c.req.limits.max_episodes
    ep = c.path / "episodes"
    ep.mkdir(exist_ok=True)
    if c.options.get("collect"):
        (c.path / "shards").mkdir(exist_ok=True)
    rows = {i: r for i in range(planned) if (r := read(ep / f"{i}.json"))}
    start = time.perf_counter()
    previous = c.resume.get("data", {}).get("wall", 0)

    def elapsed():
        return previous + time.perf_counter() - start

    def pulse(count):
        t = elapsed()
        c.progress(
            "games",
            len(rows),
            planned,
            "episodes",
            episodes_s=len(rows) / t,
            queue_depth=count,
            nodes_s=sum(r["nodes"] for r in rows.values()) / t,
            physics_ticks_s=sum(r["game_ticks"] + r["ticks"] for r in rows.values())
            / t,
            score_mean=float(np.mean([r["score"] for r in rows.values()]))
            if rows
            else None,
            eta=(planned - len(rows)) * t / len(rows) if rows else None,
        )

    c.checkpoint("games", dict(done=len(rows), wall=elapsed()))
    with ExitStack() as stack:
        neural = {}
        if c.options.get("prior") or c.options.get("value"):
            from .expert import neural_pool

            pool, neural = stack.enter_context(neural_pool(c))
        else:
            pool = stack.enter_context(workers(c.req.resources.cpu_workers))
        todo = (
            (i, c.req.seed, c.options, c.path) for i in range(planned) if i not in rows
        )
        for row in bounded(
            pool,
            play,
            todo,
            c.req.resources.queue_limit,
            pulse=pulse,
            stopping=c.stopping,
            attempts=2,
        ):
            if row:
                rows[row["episode"]] = row
                c.checkpoint("games", dict(done=len(rows), wall=elapsed()))
                pulse(0)
    if len(rows) != planned:
        raise InterruptedError
    ordered = [rows[i] for i in range(planned)]
    totals = summary(ordered, elapsed())
    if neural:
        totals.update({"leaf_" + k: v for k, v in neural.items()})
    if c.options.get("collect"):
        from .teacher_data import seal

        totals.update(seal(c, Profile.of(environment()), ordered))
    for r in ordered:
        r.pop("shard", None)
        r.pop("latency")
    write_json(c.path / "scores.json", ordered)
    c.output("scores", "scores.json", True)
    return totals | dict(
        agent=c.options.get("variant", c.options["agent"]),
        search_model=c.req.checkpoint_id,
        budget=c.options["budget"] if c.options["agent"] == "mcts" else None,
        width=c.options["width"],
        suite=c.options.get("suite", "validation"),
        observation="GT public",
    )


def execute(c):
    if "study" in c.options and c.req.job_type in ("mcts_benchmark", "rl_eval"):
        from .study_eval import measure

        return measure(c)
    if c.req.job_type == "policy_eval":
        from .comparison import compare

        return compare(c)
    if c.req.job_type == "policy_closed_loop_eval":
        if c.req.profile_id == "classic512":
            if c.options.get("recheck"):
                from .web_recheck import audit

                return audit(c)
            if c.options.get("aggregate"):
                from .web_series import combine

                return combine(c)
            if c.options.get("record"):
                from .web_film import record

                return record(c)
            from .web_closed import evaluate
        else:
            from .closed import evaluate

        return evaluate(c)
    if c.req.job_type == "policy_export":
        from .export import export

        return export(c)
    if c.req.job_type == "imitation_train":
        from .imitation import train

        return train(c)
    if c.req.job_type == "rl_train":
        from .ppo import train

        return train(c)
    if c.req.job_type == "rl_eval":
        from .evaluation import evaluate

        return evaluate(c)
    if c.req.job_type in ("mcts_rollout", "expert_iteration"):
        return games(c)
    if c.req.job_type == "mcts_benchmark":
        mode = c.options["mode"]
        if mode == "verify":
            from .verify import verify

            return verify(c)
        if mode == "sweep":
            return sweep(c)
        if mode == "roots":
            return roots(c)
        if mode == "score":
            return games(c)
    raise ValueError("unknown planning job")
