"""One watchdog implementation for all native workers, independent of the UI and ledger."""

import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil

from perception.data.schemas import digest, write_json
from perception.training.resource_guard import (
    MIN_FREE,
    alive,
    host_sample,
    lock_available,
    preflight_reason,
    record,
    supervise,
)

from .contracts import GIB, Request
from .paths import BLOCK, PROJECT, ROOT, clean, revision, run_dir
from .profiles import RECIPES, recipe_digest
from .worker import read

SAFETY = {
    "warning_pressure",
    "critical_pressure",
    "memory_budget",
    "swap_growth",
    "telemetry_failure",
    "oom",
    "invalid_loss",
    "stall",
    "low_disk",
}


def host():
    try:
        sample = host_sample(ROOT if ROOT.is_dir() else PROJECT)
        m = psutil.virtual_memory()
        try:
            io = psutil.disk_io_counters()
        except (psutil.AccessDenied, OSError, NotImplementedError):
            io = None
        sample.update(
            cpu=psutil.cpu_percent(),
            ram_total=m.total,
            ram_available=m.available,
            disk_read=io.read_bytes if io else None,
            disk_write=io.write_bytes if io else None,
        )
        return sample
    except Exception:
        return {"pressure": 0, "at": time.time()}


def reserve_for(req, active=()):
    """Reserve each working set and the strictest free-space floor exactly once."""
    group = [req, *active]
    study = any(
        item.config_id.startswith(("nm-", "web-rgb-", "web-film-", "web-compare-"))
        or item.config_id
        in ("native-incremental", "ui-production", "web-export", "web-recheck")
        for item in group
    )
    extra = max(0, 30 * GIB - MIN_FREE) if study else 0
    return sum(item.resources.estimated_disk_bytes for item in group) + extra


def admission(req, s, active=(), previous=None):
    if reason := preflight_reason(
        s,
        reserve_for(req, active),
    ):
        return reason
    if previous and s["swap"] - previous.get("swap", s["swap"]) >= GIB:
        return "swap_growth"
    if previous and (
        s.get("paged_bytes", 0) - previous.get("paged_bytes", 0)
    ) > 64 * 1024**2 * max(1, s["at"] - previous["at"]):
        return "swap_growth"
    allreq = [req, *active]
    r = [x.resources for x in allreq]
    if (
        sum(x.gpu_slots for x in r) > 1
        or sum(x.cpu_workers * x.cpu_threads_per_worker for x in r) > 8
        or sum(x.estimated_rss_bytes for x in r) > 8 * GIB
    ):
        return "slots_busy"
    if active:
        if len(active) != 1 or sum(x.gpu_slots for x in r) != 1:
            return "slots_busy"
        learner, producer = sorted(allreq, key=lambda x: -x.resources.gpu_slots)
        a, b = (RECIPES[x.config_id]["options"] for x in (learner, producer))
        capture_pair = (
            a.get("overlap")
            and b.get("overlap")
            and producer.resources.cpu_workers <= 2
        )
        independent = (
            a.get("partner") == b.get("partner") == "independent-teacher"
            and learner.job_type == "rl_train"
            and producer.job_type == "mcts_rollout"
            and producer.resources.cpu_workers <= 4
            and not producer.checkpoint_id
        )
        web_learning = (
            a.get("partner") == b.get("partner") == "web-ppo"
            and learner.job_type == "perception_train"
            and producer.job_type == "rl_train"
            and b.get("device") == "cpu"
            and producer.resources.cpu_workers <= 4
        )
        # A browser and MPS shared the unified memory pool for several
        # minutes before three consecutive pressure warnings. Keep browser
        # capture, evaluation and encoding exclusive even after a clean probe.
        if not (capture_pair or independent or web_learning):
            return "slots_busy"
    if (
        s.get("ram_available", 8 * GIB)
        < sum(x.estimated_rss_bytes for x in r) + 512 * 1024**2
    ):
        return "insufficient_headroom"
    return None


def doctor():
    r = host()
    return dict(
        architecture=platform.machine(),
        os=platform.system(),
        cores=os.cpu_count(),
        python=platform.python_version(),
        revision=revision(),
        clean=clean(),
        sample=r,
        blocked=BLOCK.exists(),
        uv_lock=digest(PROJECT / "uv.lock"),
        preflight=preflight_reason(r),
        processes=len(psutil.pids()),
        mps_probe="mps-check",
    )


def worker_project(req):
    """Only the controller operator can opt into draining one detached PPO checkout."""
    old = os.environ.get("SUIKA_PREVIOUS_PROJECT")
    if not old or req.job_type != "rl_train" or req.git_commit == revision():
        return PROJECT
    project = Path(old)
    # A missing runtime override would send the old worker to a different ledger.
    runtime = os.environ.get("SUIKA_RUNTIME")
    if (
        not runtime
        or not Path(runtime).is_absolute()
        or Path(runtime).resolve() != ROOT
        or not project.is_absolute()
        or project.resolve() != project
        or project.name != PROJECT.name
        or not (project / ".venv/bin/python").is_file()
        or not (project / "uv.lock").is_file()
        or digest(project / "uv.lock") != digest(PROJECT / "uv.lock")
    ):
        return PROJECT
    listing = subprocess.check_output(
        ["git", "-C", str(PROJECT.parent), "worktree", "list", "--porcelain", "-z"],
        timeout=5,
    )
    expected = [
        b"worktree " + os.fsencode(project.parent),
        b"HEAD " + req.git_commit.encode("ascii"),
        b"detached",
    ]
    if any(entry.split(b"\0")[:3] == expected for entry in listing.split(b"\0\0")):
        return project
    return PROJECT


def preflight(req, active, previous, *, project=PROJECT):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return "arm64_mac_required"
    if (
        req.git_commit != revision(project.parent)
        or req.config_id not in RECIPES
        or req.config_hash != recipe_digest(RECIPES[req.config_id])
        or not clean(project.parent)
    ):
        return "revision_mismatch"
    if BLOCK.exists():
        return "safety_review_required"
    if (
        not (project / "uv.lock").is_file()
        or subprocess.run(
            ["uv", "lock", "--check", "--offline"],
            cwd=project,
            timeout=10,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
    ):
        return "lock_mismatch"
    if not psutil.pids():
        return "telemetry_failure"
    if req.resources.gpu_slots and req.config_id != "mps-check":
        m = read(ROOT / "mps.json")
        if (
            m.get("lock") != digest(project / "uv.lock")
            or time.time() - m.get("at", 0) > 86400
        ):
            return "mps_probe_required"
    if (
        req.job_type in ("perception_capture", "perception_eval")
        and not (ROOT / "build/complete/built.json").is_file()
    ):
        return "full_build_required"
    if req.job_type in (
        "mcts_benchmark",
        "mcts_rollout",
        "policy_eval",
        "rl_train",
        "imitation_train",
        "rl_eval",
        "policy_closed_loop_eval",
        "expert_iteration",
    ) and not any(
        (ROOT / "build" / k / "built.json").is_file() for k in ("complete", "core")
    ):
        return "native_build_required"
    return admission(req, host(), active, previous)


def interval_usage(*, primed):
    """Optional annotations, separate from pressure, process and disk guards."""
    try:
        cpu = psutil.cpu_percent(interval=None)
    except (psutil.Error, OSError, NotImplementedError):
        cpu = None
    try:
        available = psutil.virtual_memory().available
    except (psutil.Error, OSError, NotImplementedError):
        available = None
    try:
        load = os.getloadavg()
    except (AttributeError, OSError, NotImplementedError):
        load = (None, None, None)
    return dict(
        cpu=cpu if primed else None,
        ram_available=available,
        load_1m=load[0],
        load_5m=load[1],
        load_15m=load[2],
    )


class Monitor:
    def __init__(self, d, req):
        self.d = d
        self.req = req
        self.start = time.time()
        self.cpu = {}
        self.memory = []

    def started(self, proc):
        self.pid = proc.pid
        write_json(
            self.d / "child.json", dict(pid=proc.pid, created=proc.create_time())
        )

    def poll(self, s, processes):
        cpu = 0.0
        live = {}
        for proc in processes:
            try:
                old = self.cpu.get(proc.pid, proc)
                if old.create_time() != proc.create_time():
                    old = proc
                cpu += old.cpu_percent()
                live[proc.pid] = old
            except psutil.NoSuchProcess:
                pass
        # cpu_percent needs two samples. Its initial zero is not idle time.
        primed = bool(self.cpu)
        self.cpu = live
        s.update(interval_usage(primed=primed))
        s.update(
            cpu_one_core=cpu if primed else None,
            processes=len(live),
            own_rss=s["rss_tree"],
        )
        # The ledger is a consumer only. No database or network access on this path.
        last = read(self.d / "worker.json")
        if self.req.resources.gpu_slots:
            trainer = read(self.d / "trainer.json")
            if trainer.get("pid") == self.pid and trainer.get("at", 0) >= last.get(
                "at", 0
            ):
                last = trainer
        if (
            last.get("pid") != self.pid or time.time() - last.get("at", 0) > 75
        ) and time.time() - self.start > 75:
            raise TimeoutError("worker heartbeat expired")
        for p in (ROOT / "runs").glob("*/owned.json"):
            if p.parent == self.d:
                continue
            owner = read(p)
            if not alive(owner):
                continue
            summary = read(p.parent / "heartbeat.json")
            if time.time() - summary.get("at", 0) < 15:
                s["rss_tree"] += summary.get("own_rss", 0)
        if s["pressure"] != 1 and self.req.job_type in (
            "perception_capture",
            "mcts_rollout",
            "mcts_benchmark",
            "expert_iteration",
        ):
            (self.d / "drain").touch()

    def stop(self, reason):
        (self.d / "drain").touch()


def launch_guard(j):
    d = run_dir(j)
    req = Request.model_validate_json((d / "request.json").read_bytes())
    own = lock_available(d / "guard.lock")
    if own is None:
        return 72
    legacy = None
    if req.resources.gpu_slots:
        BLOCK.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        legacy = lock_available(BLOCK.parent / "native.lock")
        if legacy is None:
            record(d, "native_busy", 74, 0, preflight=True)
            return 74
    with own:
        # Parent records PID and birth before allowing the worker to run.
        for _ in range(80):
            lease = read(d / "owned.json")
            if lease.get("pid") == os.getpid() and alive(lease):
                break
            time.sleep(0.1)
        else:
            record(d, "lease_failed", 74, 0, preflight=True)
            return 74
        if BLOCK.exists() or revision() != req.git_commit:
            record(d, "preflight_changed", 74, 0, preflight=True)
            return 74
        try:
            return supervise(
                [sys.executable, "-m", "experiment_runtime.worker", j],
                d,
                req.limits.max_wall_seconds,
                native=bool(req.resources.gpu_slots),
                monitor=Monitor(d, req),
                reserve=reserve_for(req),
            )
        finally:
            result = read(d / "guard.json")
            if not result.get("preflight") and result.get("reason") in SAFETY:
                BLOCK.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
                write_json(BLOCK, result)
            if legacy:
                legacy.close()


def launch(req, d, *, project=PROJECT):
    num = req.resources.cpu_threads_per_worker
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "LANG", "USER", "TMPDIR", "SUIKA_RUNTIME")
        if k in os.environ
    }
    env.update(
        {
            k: str(num)
            for k in (
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        }
    )
    active = "complete" if (ROOT / "build/complete/built.json").exists() else "core"
    env.update(
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        PERCEPTION_STAGE=RECIPES[req.config_id]["options"].get("stage", req.job_type),
        PYTHONPATH=os.pathsep.join(
            [
                str(project),
                str(ROOT / "build" / active / "native"),
                str(project.parent / "python"),
            ]
        ),
    )
    with (d / "console.log").open("ab") as log:
        child = subprocess.Popen(
            [
                "nice",
                "-n",
                "10",
                sys.executable
                if project == PROJECT
                else str(project / ".venv/bin/python"),
                "-m",
                "experiment_runtime.supervisor",
                req.job_id,
            ],
            cwd=project,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    info = dict(pid=child.pid, created=psutil.Process(child.pid).create_time())
    write_json(d / "owned.json", info)
    return child, info


if __name__ == "__main__":
    sys.exit(launch_guard(sys.argv[1]))
