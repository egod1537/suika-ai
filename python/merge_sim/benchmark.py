"""Run reproducible headless throughput and branch benchmarks."""

import argparse
import cProfile
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import BatchSimulator, Simulator, _default_config, build_info


def _latency(samples):
    ordered = sorted(samples)
    return {
        "mean": statistics.fmean(ordered),
        "p50": ordered[(len(ordered) - 1) * 50 // 100],
        "p95": ordered[(len(ordered) - 1) * 95 // 100],
    }


def _peak_rss_mb():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / (1024 * 1024)
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


def _summary(start, count, ticks, episodes, timeouts, samples):
    seconds = time.perf_counter() - start
    return {
        "steps": count,
        "physics_ticks_per_second": ticks / seconds,
        "decision_steps_per_second": count / seconds,
        "episodes_per_second": episodes / seconds,
        "timeout_rate": timeouts / count,
        "step_latency_ms": _latency(samples),
        "peak_rss_mb": _peak_rss_mb(),
    }


def _error_check(info):
    if info["error"]:
        raise RuntimeError(info["termination_reason"])


def _rollout(config, scenario, count, seed, warmup):
    batch = scenario.startswith("batch-")
    workers = int(scenario.split("-")[-1]) if batch else 1
    size = 8 if batch else 1
    env = BatchSimulator(size, config, workers=workers, auto_reset=True) if batch else Simulator(config)
    bins = env.schema()["actions"]

    def run(steps):
        rng = random.Random(seed)
        ticks = episodes = timeouts = 0
        samples = []
        if batch:
            env.reset([seed + i for i in range(size)])
        else:
            env.reset(seed)
        start = time.perf_counter()
        for _ in range(steps):
            actions = [rng.randrange(bins) for _ in range(size)]
            before = time.perf_counter()
            if batch:
                _, _, _, _, rows = env.step(actions)
                finished = sum("reset_seed" in row for row in rows)
            else:
                _, _, terminated, truncated, row = env.step(actions[0])
                rows = (row,)
                finished = int(terminated or truncated)
            samples.append((time.perf_counter() - before) * 1000)
            for row in rows:
                _error_check(row)
                ticks += row["physics_ticks"]
                timeouts += row["decision_timeout"]
            episodes += finished
            if finished and not batch:
                env.reset((seed + episodes) % 2**64)
        return _summary(start, steps * size, ticks, episodes, timeouts, samples)

    run(max(1, warmup // size))
    result = run(max(1, (count + size - 1) // size))
    result["workers"] = workers
    result["batch_size"] = size
    result["step_latency_scope"] = "batch_call" if batch else "single_call"
    result["config_hash"] = env.config_hash
    return result


def _branch(config, mode, count, seed, warmup):
    env = Simulator(config)
    env.reset(seed)
    rng = random.Random(seed)
    bins = env.schema()["actions"]
    for _ in range(24):
        _error_check(env.step(rng.randrange(bins))[-1])
        if env.is_finished():
            env.reset(seed)
    root = env.snapshot(mode)
    target = Simulator(config)

    def measure(branches):
        timings = {key: [] for key in ("snapshot", "restore", "clone", "step")}
        ticks = episodes = timeouts = steps = 0
        rng = random.Random(seed)
        start = time.perf_counter()
        for _ in range(branches):
            before = time.perf_counter()
            snapshot = env.snapshot(mode)
            timings["snapshot"].append((time.perf_counter() - before) * 1000)
            before = time.perf_counter()
            target.restore(snapshot)
            timings["restore"].append((time.perf_counter() - before) * 1000)
            before = time.perf_counter()
            branch = target.clone(mode)
            timings["clone"].append((time.perf_counter() - before) * 1000)
            for _ in range(4):
                before = time.perf_counter()
                _, _, terminated, truncated, info = branch.step(rng.randrange(bins))
                timings["step"].append((time.perf_counter() - before) * 1000)
                _error_check(info)
                ticks += info["physics_ticks"]
                timeouts += info["decision_timeout"]
                steps += 1
                if terminated or truncated:
                    episodes += 1
                    break
        result = _summary(start, steps, ticks, episodes, timeouts, timings["step"])
        result.update({f"{key}_latency_ms": _latency(samples) for key, samples in timings.items()})
        return result

    target.restore(root)
    measure(warmup)
    result = measure(count)
    result.update(workers=1, batch_size=1, root_turn=env.last_result()[-1]["turn"],
                  snapshot_mode=mode, config_hash=env.config_hash)
    return result


def _run_child(args):
    if args.scenario.startswith("branch-"):
        measurement = lambda: _branch(args.config, args.scenario.split("-")[-1],
                                      args.branches, args.seed, max(1, args.warmup // 16))
    else:
        measurement = lambda: _rollout(args.config, args.scenario, args.steps, args.seed, args.warmup)
    if args.profile:
        profiler = cProfile.Profile()
        result = profiler.runcall(measurement)
        profiler.dump_stats(args.profile)
    else:
        result = measurement()
    print(json.dumps(result, allow_nan=False))


def _revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _machine():
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--native-cli", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--branches", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scenario", choices=["single", "batch-1", "batch-2", "batch-4",
                                               "batch-8", "branch-exact", "branch-fast"])
    parser.add_argument("--profile", type=Path, help="Save cProfile stats for --scenario")
    args = parser.parse_args()
    if min(args.steps, args.branches, args.warmup, args.repeats) < 1 or not 0 <= args.seed <= 2**64 - 9:
        parser.error("counts must be positive and seed must be in [0, 2**64 - 9]")
    if args.profile and not args.scenario:
        parser.error("--profile requires --scenario")
    if args.scenario:
        _run_child(args)
        return

    config = args.config or _default_config
    scenarios = ["single", "batch-1", "batch-2", "batch-4", "batch-8", "branch-exact", "branch-fast"]
    report = {
        "machine": _machine(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "seed": args.seed,
        "warmup_steps": args.warmup,
        "repeats": args.repeats,
        "commit": _revision(),
        **build_info(),
        "results": {},
    }
    for scenario in scenarios:
        command = [sys.executable, "-m", "merge_sim.benchmark", "--scenario", scenario,
                   "--config", str(config), "--seed", str(args.seed), "--steps", str(args.steps),
                   "--branches", str(args.branches), "--warmup", str(args.warmup)]
        report["results"][scenario] = [
            json.loads(subprocess.check_output(command, text=True)) for _ in range(args.repeats)
        ]
    if args.native_cli:
        command = [str(args.native_cli.resolve()), str(config), str(args.seed), "--benchmark",
                   str(args.steps), str(args.warmup)]
        report["results"]["native"] = [
            json.loads(subprocess.check_output(command, text=True)) for _ in range(args.repeats)
        ]
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(args.output)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
