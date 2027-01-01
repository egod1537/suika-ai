"""Paired microbenchmark of a single +16 API call with and without online shaping.

Use a replayed action, not a sampled policy decision. Cost of checking traces
and recording state hashes is excluded symmetrically. Training uses a different
path which scores a whole rollout at once.
"""

import argparse
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired
from planning.state import seed_for

from .batch import DEFAULT, extract
from .futures import HOLD, LEGACY, new_world, step
from .next_bench import read
from .reward import delta

CONFIG = dict(gamma=0.995, scale=0.2, discount="decision", reward_scale=48, hold=16)
W = np.asarray(DEFAULT.weights, dtype=np.float64)
QUANTILES = (50, 95, 99)


def potential(obs, p, line):
    return float(extract(obs, p, line, native=True)[0] @ W)


def episode(env, p, game, enabled):
    ob, _ = env.reset(game["seed"])
    line = env.frame_state()["danger_line"]
    e = potential(ob, p, line) if enabled else 0.0
    elapsed = []
    journal = []
    total = removed = 0
    for i, q in enumerate(game["trace"], 1):
        a = q["action"]
        if (
            not ob["action_mask"][a]
            or q["waits"]
            or q["token"] != int(ob["global"][: p.S].argmax())
        ):
            raise ValueError("illegal input or timing")
        t = perf_counter_ns()
        ob, r, term, cut, info = step(env, a)
        training_reward = float(r)
        if enabled:
            after = potential(ob, p, line)
            training_reward += CONFIG["reward_scale"] * float(
                delta(e, after, term, 1, CONFIG["gamma"], CONFIG["scale"])
            )
            e = after
        cost = perf_counter_ns() - t
        elapsed.append(cost)
        total += r
        removed += sum(m["result_type"] is None for m in info["merge_events"])
        if (
            cut
            or term != (i == game["drops"])
            or not np.isfinite(training_reward)
            or total != q["score"]
            or total != env.score
            or removed != q["removed"]
            or q["ticks"] != info["total_physics_ticks"]
            or info["turn"] != i
        ):
            raise ValueError("recording drift")
        journal.append(
            (env.state_hash(), info["merge_events"], total, q["ticks"], term)
        )
    if (
        total != game["score"]
        or len(elapsed) != game["drops"]
        or game["termination_reason"] != "gameover"
    ):
        raise ValueError("incomplete replay")
    return digest_obj(journal), elapsed


def run_pair(env, p, game, index):
    order = ("base", "online") if index % 2 == 0 else ("online", "base")
    records = {k: episode(env, p, game, k == "online") for k in order}
    if records["base"][0] != records["online"][0]:
        raise ValueError("changing reward changed a transition")
    return dict(
        index=index,
        seed=game["seed"],
        first=order[0],
        score=game["score"],
        ticks=game["ticks"],
        drops=game["drops"],
        journal=records["base"][0],
        base=records["base"][1],
        online=records["online"][1],
    )


def summarize(records):
    if (
        not records
        or len(records) % 2
        or len({q["seed"] for q in records}) != len(records)
        or [q["index"] for q in records] != list(range(len(records)))
    ):
        raise ValueError("expected even distinct cases")
    public = []
    for i, q in enumerate(records):
        if (
            q["first"] != ("base" if i % 2 == 0 else "online")
            or not q["drops"]
            or not len(q["base"]) == len(q["online"]) == q["drops"]
            or min(q["base"] + q["online"]) <= 0
        ):
            raise ValueError("wrong pairing or timings")
        row = {k: v for k, v in q.items() if k not in ("base", "online")}
        for name in ("base", "online"):
            qs = np.percentile(q[name], QUANTILES) / 1000
            row.update(
                {
                    f"{name}_p{k}_us": float(v)
                    for k, v in zip(QUANTILES, qs, strict=True)
                }
            )
        public.append(row)
    groups = {}
    for order in ("base", "online", "both"):
        selected = [r for r in records if order == "both" or r["first"] == order]
        measures = {}
        for k in ("base", "online"):
            elapsed = np.concatenate([row[k] for row in selected])
            measures[k] = {
                f"p{n}_us": float(q / 1000)
                for n, q in zip(
                    QUANTILES, np.percentile(elapsed, QUANTILES), strict=True
                )
            }
        ratio = measures["online"]["p95_us"] / measures["base"]["p95_us"] - 1
        groups[order] = dict(
            episodes=len(selected), drops=len(elapsed), **measures, p95_relative=ratio
        )
    check = paired(*[[r[f"{s}_p95_us"] for r in public] for s in ("base", "online")])
    return public, dict(by_first=groups, mean_of_paired_p95_us=check)


def publish(folder, out):
    data = read(folder / "motion-probe-128.json")
    env, p = new_world()
    if (
        digest_obj(data["spec"]) != data["contract"]
        or p.config_hash != data["spec"]["profile"]
        or data["spec"]["actor"] != LEGACY
        or p.actions != 512
        or p.hz != 50
        or HOLD != CONFIG["hold"]
        or DEFAULT.potential_scale != CONFIG["scale"]
    ):
        raise ValueError("inconsistent calibration workload")
    settings = psutil.Process()
    samples = []
    for i in range(128):
        rec = read(folder / "motion-v2" / f"{i:03}.json")
        game = rec["games"][0]
        if (
            rec["contract"] != data["contract"]
            or game["mode"] != "fixed16"
            or game["seed"] != seed_for(data["spec"]["panel"], i)
        ):
            raise ValueError("wrong source")
        samples.append(game)
    run_pair(env, p, samples[0], 0)
    psutil.cpu_percent()
    records = []
    for i, game in enumerate(samples):
        records.append(run_pair(env, p, game, i))
        if (i + 1) % 16 == 0:
            print(i + 1, len(samples), flush=True)
    cpu = psutil.cpu_percent()
    public, results = summarize(records)
    target = out / "step-cost.csv"
    export(target, table(tuple(public[0]), public))
    export(
        target.with_suffix(".json"),
        dict(
            **results,
            source=data["contract"],
            settings=CONFIG,
            profile=p.config_hash,
            code=digest(Path(__file__)),
            rows_sha256=digest(target),
            platform=platform.system(),
            arch=platform.machine(),
            python=platform.python_version(),
            cpu_percent=cpu,
            logical_cpus=psutil.cpu_count(),
            affinity=settings.cpu_affinity()
            if hasattr(settings, "cpu_affinity")
            else None,
            units="microseconds per action",
            rss_bytes=settings.memory_info().rss,
            scope="One preselected fixed-16 replay per seed. Same trace under both paths. Alternating order with one warmup pair excluded. Online unbatched shaping, no inference. Host under shared load.",
        ),
    )
    print(results["by_first"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = cli.parse_args()
    publish(args.folder, args.out)
