"""External native-job supervisor. The parent owns the child and the advisory lock."""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

from ..data.schemas import write_json

GIB = 1024**3
SOFT_SAMPLES = 3


def host_sample(path):
    def sysctl(key):
        return subprocess.check_output(
            ["sysctl", "-n", key], text=True, timeout=4
        ).strip()

    pressure = int(sysctl("kern.memorystatus_vm_pressure_level"))
    match = re.search(r"used\s*=\s*([\d.]+)([KMGT])", sysctl("vm.swapusage"))
    if not match or pressure not in (1, 2, 4):
        raise ValueError("unknown host telemetry")
    swap = float(match[1]) * 1024 ** ("KMGT".index(match[2]) + 1)
    return dict(pressure=pressure, swap=swap, disk=shutil.disk_usage(path).free)


class Budget:
    def __init__(self, swap):
        self.initial_swap = swap
        self.counts = {}

    def reason(self, sample):
        if sample["pressure"] == 4:
            return "critical_pressure"
        flags = dict(
            warning_pressure=sample["pressure"] == 2,
            low_disk=sample["disk"] < 20 * GIB,
            process_rss=sample["max_rss"] >= 5 * GIB,
            swap_growth=sample["swap"] - self.initial_swap >= GIB,
        )
        for key, condition in flags.items():
            self.counts[key] = self.counts.get(key, 0) + 1 if condition else 0
            if self.counts[key] >= SOFT_SAMPLES:
                return key
        return None


def supervise(command, directory, seconds, sample=host_sample, interval=10, grace=30):
    directory = Path(directory)
    first = sample(directory)
    if first["pressure"] != 1 or first["disk"] < 20 * GIB:
        write_json(
            directory / "guard.json", dict(reason="preflight_pressure_or_disk", **first)
        )
        raise RuntimeError("host pressure or disk outside start budget")
    budget = Budget(first["swap"])
    started = time.monotonic()
    child = subprocess.Popen(
        command, env=os.environ | {"PERCEPTION_WATCHED": "1"}, start_new_session=True
    )
    proc = psutil.Process(child.pid)
    reason = "completed"
    interrupted = False

    def request_stop(*_):
        nonlocal interrupted
        interrupted = True

    handler = signal.signal(signal.SIGTERM, request_stop)
    try:
        while child.poll() is None:
            if (
                interrupted
                or (directory / "stop").exists()
                or time.monotonic() - started >= seconds
            ):
                reason = (
                    "stop_requested"
                    if interrupted or (directory / "stop").exists()
                    else "wall_clock"
                )
                break
            s = sample(directory)
            processes = [proc, *proc.children(recursive=True)]
            sizes = []
            for item in processes:
                try:
                    sizes.append(item.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
            s.update(
                rss_tree=sum(sizes),
                max_rss=max(sizes, default=0),
                elapsed=time.monotonic() - started,
            )
            print(json.dumps({"resource": s}), flush=True)
            write_json(directory / "heartbeat.json", s)
            limit = budget.reason(s)
            if limit:
                reason = limit
                break
            try:
                child.wait(
                    timeout=min(
                        interval, max(0.01, seconds - (time.monotonic() - started))
                    )
                )
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        reason = "supervisor_error"
        raise
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                # Owned job group only. Training uses workers=0.
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        write_json(
            directory / "guard.json",
            dict(
                reason=reason,
                exit_code=child.returncode,
                elapsed=time.monotonic() - started,
            ),
        )
        signal.signal(signal.SIGTERM, handler)
    return child.returncode


def lock_available(path):
    import fcntl

    fd = open(path, "a+")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        return None
    return fd


def job(action, run, stage=None, config="configs/train_mps_safe.yaml"):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run):
        raise ValueError("invalid run id")
    if sys.platform != "darwin":
        raise RuntimeError("native job control requires macOS")
    root = Path("runtime")
    directory = root / "runs" / run
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "job.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    if stage is None:
        stage = state.get("stage", "batch") if action == "resume" else "batch"

    def alive():
        try:
            return (
                abs(psutil.Process(state["pid"]).create_time() - state["created"])
                < 0.01
            )
        except (KeyError, psutil.NoSuchProcess):
            return False

    if action == "status":
        return {
            **state,
            "running": alive(),
            "guard": json.loads((directory / "guard.json").read_text())
            if (directory / "guard.json").exists()
            else None,
        }
    if action == "stop":
        if alive():
            (directory / "stop").touch()
        return dict(requested=alive())
    fd = lock_available(root / "native.lock")
    if fd is None:
        raise RuntimeError("a supervised job is already running")
    with fd:
        if alive():
            raise RuntimeError("duplicate run id")
        if action == "resume" and not (directory / "latest.pt").exists():
            raise FileNotFoundError("no latest checkpoint")
        if action == "start" and (directory / "latest.pt").exists():
            raise FileExistsError("run already has a checkpoint")
        if action == "resume" and state.get("stage") == "batch":
            raise ValueError(
                "one-batch diagnostics use a fresh run id for the next stage"
            )
        (directory / "stop").unlink(missing_ok=True)
        (directory / "guard.json").unlink(missing_ok=True)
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
            config,
            "--output",
            str(directory),
        ]
        if stage == "batch":
            child_cmd.append("--batch-probe")
        if stage == "100":
            child_cmd += ["--stop-after-steps", "100"]
        if action == "resume":
            child_cmd += ["--resume", str(directory / "latest.pt")]
        seconds = {"batch": 180, "100": 600, "pilot": 600, "train": 3600}[stage]
        cmd = [
            sys.executable,
            "-m",
            __name__,
            "--directory",
            str(directory),
            "--seconds",
            str(seconds),
            "--",
            *child_cmd,
        ]
        with (logs / (run + ".log")).open("a") as log:
            child = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(fd.fileno(),),
            )
        state = dict(
            run_id=run,
            pid=child.pid,
            created=psutil.Process(child.pid).create_time(),
            stage=stage,
        )
        write_json(state_path, state)
        return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.exit(supervise(args.command[1:], args.directory, args.seconds))
