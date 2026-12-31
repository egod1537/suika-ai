"""Parent-owned native training, PID lifetime and host/device budgets."""

import argparse
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import yaml

from ..data.schemas import write_json

GIB = 1024**3
SOFT_SAMPLES = 3
FRACTION = 0.40
MIN_FREE = 20 * GIB
STAGE_LIMITS = {"batch": 180, "100": 600, "pilot": 600, "train": 3600}
SAFE_REASONS = {"completed", "wallclock", "user_stop"}


def host_sample(path):
    def sysctl(key):
        return subprocess.check_output(
            ["sysctl", "-n", key], text=True, timeout=4
        ).strip()

    pressure = int(sysctl("kern.memorystatus_vm_pressure_level"))
    match = re.search(r"used\s*=\s*([\d.]+)([KMGT])", sysctl("vm.swapusage"))
    vm = subprocess.check_output(["vm_stat"], text=True, timeout=4)
    page = re.search(r"page size of (\d+) bytes", vm)
    outs = re.search(r"Swapouts:\s*(\d+)", vm)
    if not (match and page and outs) or pressure not in (1, 2, 4):
        raise ValueError("unknown host telemetry")
    swap = float(match[1]) * 1024 ** ("KMGT".index(match[2]) + 1)
    return dict(
        pressure=pressure,
        swap=swap,
        disk=shutil.disk_usage(path).free,
        paged_bytes=int(page[1]) * int(outs[1]),
        at=time.time(),
    )


def preflight_reason(s, reserve=0):
    if s.get("pressure") not in (1, 2, 4) or any(
        not isinstance(s.get(k), (int, float)) or not math.isfinite(s[k]) or s[k] < 0
        for k in ("swap", "disk")
    ):
        return "telemetry_failure"
    if s["pressure"] != 1:
        return "critical_pressure" if s["pressure"] == 4 else "warning_pressure"
    if s["disk"] < MIN_FREE + reserve:
        return "low_disk"
    return None


class Budget:
    def __init__(self, swap):
        self.initial_swap = swap
        self.counts = {}
        self.last = None

    def reason(self, sample):
        if preflight_reason(sample) == "telemetry_failure":
            return "telemetry_failure"
        if sample["pressure"] == 4:
            return "critical_pressure"
        if (
            self.last is not None
            and "paged_bytes" in sample
            and "paged_bytes" in self.last
        ):
            dt = sample["at"] - self.last["at"]
            if (
                dt >= 1
                and (sample["paged_bytes"] - self.last["paged_bytes"]) / dt
                > 64 * 1024**2
            ):
                return "swap_growth"
        self.last = sample
        driver = sample.get("driver_allocated_memory", 0)
        limit = min(6 * GIB, FRACTION * sample.get("recommended_max_memory", 16 * GIB))
        flags = dict(
            warning_pressure=sample["pressure"] == 2,
            low_disk=sample["disk"] < MIN_FREE,
            process_rss=sample["max_rss"] >= 5 * GIB,
            tree_rss=sample.get("rss_tree", 0) >= 8 * GIB,
            driver=driver >= limit,
            swap_growth=sample["swap"] - self.initial_swap >= GIB,
        )
        for key, condition in flags.items():
            self.counts[key] = self.counts.get(key, 0) + 1 if condition else 0
            if self.counts[key] >= SOFT_SAMPLES:
                return key
        return None


def read_heartbeat(directory, pid, started, now):
    path = directory / "trainer.json"
    if not path.exists():
        if now - started > 60:
            raise TimeoutError("startup heartbeat missing")
        return {}
    data = json.loads(path.read_bytes())
    if data.get("pid") != pid or data["at"] < started - 1:
        if now - started > 60:
            raise TimeoutError("stale process heartbeat")
        return {}
    if now - data["at"] > 60:
        raise TimeoutError("stalled trainer")
    if (
        data["at"] > now + 2
        or any(
            type(data.get(k)) is not int or data[k] < 0
            for k in (
                "current_allocated_memory",
                "driver_allocated_memory",
                "recommended_max_memory",
            )
        )
        or data["recommended_max_memory"] == 0
    ):
        raise ValueError("missing MPS heartbeat telemetry")
    return {
        k: data[k]
        for k in (
            "current_allocated_memory",
            "driver_allocated_memory",
            "recommended_max_memory",
            "step",
            "epoch",
            "samples_s",
            "queue_depth",
            "eta",
        )
    }


def classified_error(exc):
    if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
        return "oom"
    if isinstance(exc, FloatingPointError) or any(
        k in str(exc).lower() for k in ("non-finite", "nonfinite", "invalid loss")
    ):
        return "invalid_loss"
    if "low_disk" in str(exc):
        return "low_disk"
    if "telemetry" in str(exc):
        return "telemetry_failure"
    return "crash"


def record(directory, reason, code, elapsed, **details):
    state = dict(
        reason=reason, exit_code=code, elapsed=elapsed, at=time.time(), **details
    )
    write_json(directory / "guard.json", state)
    with (directory / "guard_history.jsonl").open("a") as f:
        f.write(json.dumps(state, allow_nan=False) + "\n")
    return state


def supervise(
    command,
    directory,
    seconds,
    sample=host_sample,
    interval=5,
    grace=30,
    *,
    native=False,
    reserve=0,
    monitor=None,
):
    directory = Path(directory)
    began = time.monotonic()
    try:
        first = sample(directory)
        reason = preflight_reason(first, reserve)
    except Exception:
        first = {}
        reason = "telemetry_failure"
    if reason:
        record(directory, reason, 74, 0.0, preflight=True)
        raise RuntimeError("host telemetry, pressure or disk outside start budget")
    budget = Budget(first["swap"])
    budget.last = first
    write_json(directory / "preflight_host.json", first)
    requested = False

    def request_stop(*_):
        nonlocal requested
        requested = True

    handler = signal.signal(signal.SIGTERM, request_stop)
    reason = "completed"
    limit = None
    child = None
    killed = False
    try:
        if (directory / "stop").exists():
            reason = "user_stop"
            return 0
        started = time.time()
        child = subprocess.Popen(
            command,
            env=os.environ
            | {"PERCEPTION_WATCHED": "1", "PERCEPTION_PARENT_PID": str(os.getpid())},
            start_new_session=True,
        )
        proc = psutil.Process(child.pid)
        if monitor is not None:
            monitor.started(proc)
        while child.poll() is None:
            elapsed = time.monotonic() - began
            if requested or (directory / "stop").exists() or elapsed >= seconds:
                reason = (
                    "user_stop"
                    if requested or (directory / "stop").exists()
                    else "wallclock"
                )
                break
            try:
                s = sample(directory)
                if native:
                    s.update(read_heartbeat(directory, child.pid, started, time.time()))
                processes = [proc, *proc.children(recursive=True)]
                sizes = []
                for item in processes:
                    try:
                        sizes.append(item.memory_info().rss)
                    except psutil.NoSuchProcess:
                        continue
                s.update(
                    rss_tree=sum(sizes),
                    max_rss=max(sizes, default=0),
                    elapsed=elapsed,
                    swap_delta=s["swap"] - first["swap"],
                    at=s.get("at", time.time()),
                )
                if monitor is not None:
                    monitor.poll(s, processes)
                with (directory / "resource.jsonl").open("a") as f:
                    f.write(json.dumps(s, allow_nan=False) + "\n")
                write_json(directory / "heartbeat.json", s)
                if s["disk"] < MIN_FREE + reserve:
                    reason = "low_disk"
                    break
                limit = budget.reason(s)
                if limit:
                    reason = (
                        "memory_budget"
                        if limit in ("process_rss", "tree_rss", "driver")
                        else limit
                    )
                    break
            except TimeoutError:
                reason = "stall"
                break
            except psutil.NoSuchProcess:
                if child.poll() is not None:
                    break
                reason = "telemetry_failure"
                break
            except Exception:
                reason = "telemetry_failure"
                break
            until = min(began + seconds, time.monotonic() + interval)
            while time.monotonic() < until and child.poll() is None:
                if requested or (directory / "stop").exists():
                    break
                try:
                    child.wait(timeout=min(0.5, max(0.001, until - time.monotonic())))
                except subprocess.TimeoutExpired:
                    pass
    except BaseException as exc:
        reason = classified_error(exc)
        raise
    finally:
        if child is not None and child.poll() is None:
            if monitor is not None:
                monitor.stop(reason)
            child.terminate()
            try:
                child.wait(
                    timeout=min(grace, 3) if reason == "critical_pressure" else grace
                )
            except subprocess.TimeoutExpired:
                if child.poll() is None and os.getpgid(child.pid) == child.pid:
                    os.killpg(child.pid, signal.SIGKILL)
                    killed = True
                child.wait()
        code = child.returncode if child else (0 if reason == "user_stop" else 1)
        if code and reason in ("completed", "wallclock"):
            failure = directory / "failure.json"
            reason = "crash"
            if failure.is_file():
                try:
                    reason = json.loads(failure.read_bytes()).get("reason", "crash")
                except ValueError:
                    pass
        if native and child and reason == "completed":
            try:
                if not read_heartbeat(directory, child.pid, started, time.time()):
                    reason = "telemetry_failure"
            except (OSError, KeyError, ValueError, TimeoutError):
                reason = "telemetry_failure"
        record(
            directory,
            reason,
            code,
            time.monotonic() - began,
            limit=limit,
            killed=killed,
            preflight=False,
        )
        signal.signal(signal.SIGTERM, handler)
    return code


def lock_available(path):
    import fcntl

    fd = open(path, "a+")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        return None
    return fd


def alive(state):
    try:
        proc = psutil.Process(state["pid"])
        return (
            abs(proc.create_time() - state["created"]) < 0.01
            and proc.is_running()
            and proc.status() != psutil.STATUS_ZOMBIE
        )
    except (KeyError, psutil.NoSuchProcess):
        return False


def _json(path):
    return json.loads(path.read_bytes()) if path.exists() else None


def launch_check(directory, reserve):
    # Run the full doctor only after a lightweight OS-only safety check.
    if platform.machine() != "arm64":
        raise RuntimeError("native MPS jobs require arm64")
    try:
        sample = host_sample(directory)
        reason = preflight_reason(sample, reserve)
    except Exception:
        reason = "telemetry_failure"
    if reason:
        record(directory, reason, 74, 0.0, preflight=True)
        raise RuntimeError(f"blocked before launch: {reason}")
    try:
        doctor = subprocess.run(
            ["sh", "scripts/doctor_mac.sh"],
            text=True,
            capture_output=True,
            timeout=45,
            check=True,
        )
        device = json.loads(doctor.stdout.strip().splitlines()[-1])
        if not (
            device["mps_available"]
            and device["mps_built"]
            and device["architecture"] == "arm64"
        ):
            raise RuntimeError("native MPS unavailable")
        now = host_sample(directory)
        write_json(
            directory / "doctor.json",
            dict(device=device, host=now, swap_delta=now["swap"] - sample["swap"]),
        )
        reason = preflight_reason(now, reserve)
        if now["swap"] - sample["swap"] >= GIB:
            reason = "swap_growth"
    except Exception:
        reason = "telemetry_failure"
    if reason:
        record(directory, reason, 74, 0.0, preflight=True)
        raise RuntimeError(f"blocked before launch: {reason}")


def job(
    action, run, stage=None, config=None, *, seconds=None, steps=None, acknowledge=False
):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run):
        raise ValueError("invalid run id")
    if sys.platform != "darwin":
        raise RuntimeError("native job control requires macOS")
    root = Path("runtime")
    directory = root / "runs" / run
    state_path = directory / "job.json"
    state = _json(state_path) or {}
    if action == "status":
        return {
            **state,
            "running": alive(state),
            "guard": _json(directory / "guard.json"),
            "progress": _json(directory / "trainer.json"),
            "resources": _json(directory / "heartbeat.json"),
            "latest": str(directory / "latest.pt")
            if (directory / "latest.pt").exists()
            else None,
        }
    if action == "stop":
        running = alive(state)
        if running:
            (directory / "stop").touch()
        return dict(requested=running)
    if action not in ("start", "resume"):
        raise ValueError("invalid job operation")
    directory.mkdir(parents=True, exist_ok=True)
    if stage is None:
        stage = state.get("stage", "batch") if action == "resume" else "batch"
    if config is None:
        config = (
            state.get("config", "configs/train_mps_safe.yaml")
            if action == "resume"
            else "configs/train_mps_safe.yaml"
        )
    if stage not in STAGE_LIMITS:
        raise ValueError("invalid stage")
    seconds = (
        STAGE_LIMITS[stage]
        if seconds is None
        else min(int(seconds), STAGE_LIMITS[stage])
    )
    if seconds <= 0 or (steps is not None and steps < 1):
        raise ValueError("invalid stage budget")
    spec = yaml.safe_load(Path(config).read_bytes())
    if spec["device"] != "mps" or not (
        1 <= spec["epochs"] <= 30
        and spec["batch"] in (2, 4, 8, 16)
        and spec["batch"] * spec["accumulate"] == 16
        and spec.get("workers", 0) in (0, 1, 2)
    ):
        raise ValueError("outside native training profile")
    if stage == "batch" and spec.get("workers", 0) != 0:
        raise ValueError("initial probe requires workers=0")
    if stage == "100":
        steps = min(100, steps or 100)
    reserve = 512 * 1024**2
    # One advisory lock for the worktree and one for this user's other worktrees.
    shared = Path.home() / ".cache" / "merge-perception"
    shared.mkdir(exist_ok=True, parents=True)
    block = shared / "safety-stop.json"
    fd = lock_available(shared / "native.lock")
    if fd is None:
        raise RuntimeError("a supervised job is already running")
    with fd:
        local = lock_available(root / "native.lock")
        if local is None:
            raise RuntimeError("worktree already busy")
        with local:
            if alive(state):
                raise RuntimeError("duplicate run id")
            if block.exists() and not acknowledge:
                raise RuntimeError("safety stop needs review and acknowledgement")
            if action == "resume" and not (directory / "latest.pt").exists():
                raise FileNotFoundError("no latest checkpoint")
            if action == "start" and (directory / "latest.pt").exists():
                raise FileExistsError("run already has a checkpoint")
            if action == "resume" and (
                state.get("stage") != stage or stage in ("batch", "pilot")
            ):
                raise ValueError("resume requires the original non-diagnostic stage")
            launch_check(directory, reserve)
            if acknowledge and block.exists():
                block.unlink()
            for name in (
                "stop",
                "guard.json",
                "failure.json",
                "trainer.json",
                "heartbeat.json",
            ):
                (directory / name).unlink(missing_ok=True)
            logs = root / "logs"
            logs.mkdir(exist_ok=True)
            child_cmd = [
                "nice",
                "-n",
                "10",
                sys.executable,
                "-m",
                "perception.cli",
                "train",
                "--config",
                str(config),
                "--output",
                str(directory),
            ]
            if stage == "batch":
                child_cmd.append("--batch-probe")
            if stage == "pilot":
                child_cmd.append("--pilot")
            if steps is not None:
                child_cmd += ["--stop-after-steps", str(steps)]
            if action == "resume":
                child_cmd += ["--resume", str(directory / "latest.pt")]
            cmd = [
                sys.executable,
                "-m",
                __name__,
                "--directory",
                str(directory),
                "--seconds",
                str(seconds),
                "--block",
                str(block),
                "--",
                *child_cmd,
            ]
            env = os.environ | dict(
                PYTORCH_ENABLE_MPS_FALLBACK="0",
                OMP_NUM_THREADS="3",
                MKL_NUM_THREADS="3",
                OPENBLAS_NUM_THREADS="3",
                VECLIB_MAXIMUM_THREADS="3",
                PERCEPTION_STAGE=stage,
                PYTHONUNBUFFERED="1",
            )
            with (logs / (run + ".log")).open("a") as log:
                child = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    pass_fds=(fd.fileno(), local.fileno()),
                    env=env,
                )
            state = dict(
                run_id=run,
                pid=child.pid,
                created=psutil.Process(child.pid).create_time(),
                stage=stage,
                config=str(config),
                seconds=seconds,
                steps=steps,
            )
            write_json(state_path, state)
            return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--block", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        result = supervise(
            args.command[1:],
            args.directory,
            args.seconds,
            native=True,
            reserve=512 * 1024**2,
        )
    finally:
        state = _json(args.directory / "guard.json") or {"reason": "crash"}
        if state["reason"] not in SAFE_REASONS and not state.get("preflight"):
            write_json(args.block, state)
    return result if state["reason"] in SAFE_REASONS else (result or 74)


if __name__ == "__main__":
    sys.exit(main())
