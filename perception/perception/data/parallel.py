"""Spawn-only episode workers. At most one episode per pipe and two write grants."""

import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
import traceback
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from multiprocessing.connection import wait
from pathlib import Path

import psutil

from ..adapters.display import RENDERER
from ..contracts import SIM_SCHEMA, WEB_RENDERER
from ..locking import exclusive
from .provider_simulator import SimulatorProvider
from .regions import UI_SIZE, pixels
from .schemas import digest
from .shards import (
    atomic_file,
    atomic_json,
    canonical,
    fingerprint,
    prepare,
    recover,
    save,
)
from .transforms import Geometry
from .validate import tasks, validate

GIB = 1024**3


def disk_budget(root, floor_gib, reserve=0):
    if shutil.disk_usage(root).free < max(20, floor_gib) * GIB + reserve:
        raise OSError("low_disk")


def _worker(pipe, settings, root, identity):
    stack = ExitStack()
    try:
        if settings.get("provider") == "web":
            from ..adapters.web import browser
            from .provider_web import WebProvider

            provider = WebProvider(settings, stack.enter_context(browser()))
        else:
            provider = SimulatorProvider(settings)
        while True:
            task = pipe.recv()
            if task is None:
                return
            ep, data, labels, stats = prepare(provider, task)
            ready = time.perf_counter()
            pipe.send(("ready", int(data.nbytes)))
            if pipe.recv() != "write":
                raise RuntimeError("missing write grant")
            at = time.perf_counter()
            stats["writer_wait"] = at - ready
            save(root, settings["storage"], ep, data, labels, identity)
            stats["write"] = time.perf_counter() - at
            del data, labels
            pipe.send(("done", stats))
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        pipe.send(("error", traceback.format_exc(limit=6)))
    finally:
        stack.close()
        pipe.close()


@dataclass(eq=False)
class Slot:
    process: object
    pipe: object
    task: dict
    started: float
    waiting: int = 0
    writing: int = 0

    def close(self):
        if self.process.is_alive():
            try:
                self.pipe.send(None)
            except (EOFError, BrokenPipeError, OSError):
                pass
            self.process.join(0.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(3)
        if self.process.is_alive():
            self.process.kill()
        self.process.join()
        self.pipe.close()
        self.process.close()


def run_pool(
    settings, root, identity, pending, workers, *, target=_worker, control=None
):
    ctx = mp.get_context("spawn")
    # Set before spawn so even imported native math libraries start single-threaded.
    thread_vars = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    old = {k: os.environ.get(k) for k in thread_vars}
    os.environ.update(dict.fromkeys(thread_vars, "1"))
    work = iter(pending)
    retry, attempts, slots = deque(), {}, []
    start = heartbeat = sample = time.monotonic()
    cpu = []
    host = psutil.Process()
    psutil.cpu_percent()
    report = dict(
        workers=workers,
        completed=0,
        failures=0,
        peak_active=0,
        peak_waiting=0,
        peak_writing=0,
        peak_rss=host.memory_info().rss,
        min_available=psutil.virtual_memory().available,
        timings={},
        cpu_temperature_c=None,
        poll_max_ms=0.0,
    )

    def spawn(task):
        parent, child = ctx.Pipe()
        process = ctx.Process(target=target, args=(child, settings, root, identity))
        process.start()
        child.close()
        slots.append(Slot(process, parent, task, time.monotonic()))
        parent.send(task)

    def stopping():
        return control is not None and control.stopping()

    def fill():
        while len(slots) < workers and not stopping():
            task = retry.popleft() if retry else next(work, None)
            if task is None:
                break
            spawn(task)
        report["peak_active"] = max(report["peak_active"], len(slots))

    def fail(slot, reason):
        task = slot.task
        key = task["episode_id"]
        count = attempts[key] = attempts.get(key, 0) + 1
        report["failures"] += 1
        with (root.parent / "errors.jsonl").open("ab") as f:
            f.write(canonical(dict(task=task, attempt=count, reason=reason)) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        slot.close()
        slots.remove(slot)
        if count > 2 or "low_disk" in reason:
            raise RuntimeError(
                f"episode {key} aborted after {count} attempts: {reason}"
            )
        retry.append(task)

    try:
        fill()
        while slots:
            then = time.monotonic()
            ready = wait([s.pipe for s in slots], timeout=0.1)
            now = time.monotonic()
            report["poll_max_ms"] = max(report["poll_max_ms"], (now - then) * 1000)
            if now - sample >= 0.25:
                rss = host.memory_info().rss
                for s in slots:
                    try:
                        rss += psutil.Process(s.process.pid).memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                report["peak_rss"] = max(report["peak_rss"], rss)
                free = psutil.virtual_memory().available
                report["min_available"] = min(report["min_available"], free)
                if free < 2 * GIB:
                    raise MemoryError("low host headroom")
                cpu.append(psutil.cpu_percent())
                sample = now
            for s in list(slots):
                if s.pipe in ready:
                    try:
                        event, value = s.pipe.recv()
                    except (EOFError, OSError):
                        fail(s, f"worker exit {s.process.exitcode}")
                        continue
                    if event == "error":
                        fail(s, str(value))
                    elif event == "ready":
                        s.waiting = value
                    elif event == "done" and s.writing:
                        for name, seconds in value.items():
                            times = report["timings"]
                            times[name] = times.get(name, 0) + seconds
                        s.writing = 0
                        report["completed"] += 1
                        if control:
                            control.progress(
                                "capture",
                                report["completed"],
                                len(pending),
                                "episodes",
                                queue_depth=len(slots),
                                windows_s=report["completed"]
                                * settings["windows_per_episode"]
                                / max(0.001, now - start),
                            )
                        task = (
                            None
                            if stopping()
                            else (retry.popleft() if retry else next(work, None))
                        )
                        if task is None:
                            s.close()
                            slots.remove(s)
                        else:
                            s.task = task
                            s.started = time.monotonic()
                            s.pipe.send(task)
                    else:
                        fail(s, "bad worker protocol")
                elif now - s.started > settings["lease_seconds"]:
                    fail(s, "episode lease expired")
                elif not s.process.is_alive():
                    fail(s, f"worker exit {s.process.exitcode}")
            fill()
            waiting = sorted((s for s in slots if s.waiting), key=lambda s: s.started)
            report["peak_waiting"] = max(report["peak_waiting"], len(waiting))
            for s in waiting:
                if sum(bool(x.writing) for x in slots) >= min(2, workers):
                    break
                disk_budget(
                    root,
                    settings["min_free_gib"],
                    sum(x.writing for x in slots) + s.waiting + 8 * 1024**2,
                )
                s.writing, s.waiting = s.waiting, 0
                s.pipe.send("write")
            report["peak_writing"] = max(
                report["peak_writing"], sum(bool(s.writing) for s in slots)
            )
            if now - heartbeat >= 30:
                progress = {
                    "episodes": report["completed"],
                    "total": len(pending),
                    "queue": len(waiting),
                    "elapsed": now - start,
                    "eta": (now - start) * (len(pending) / report["completed"] - 1)
                    if report["completed"]
                    else None,
                }
                atomic_json(root.parent / "generation.json", progress)
                print(json.dumps(progress), flush=True)
                heartbeat = now
    finally:
        for s in slots:
            s.close()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if stopping() and report["completed"] < len(pending):
        control.checkpoint("capture", dict(completed=report["completed"]))
        raise InterruptedError("capture paused at episode boundary")
    report["cpu_percent"] = sum(cpu) / len(cpu) if cpu else psutil.cpu_percent()
    report["pool_seconds"] = time.monotonic() - start
    return report


def plan(settings, windows):
    web = settings.get("provider") == "web"
    if web:
        from .provider_web import web_profile

        p = web_profile()
        stride = settings["layout"]["stride"]
    else:
        provider = SimulatorProvider(settings)
        p = provider.profile
        stride = provider.stride
    size = settings["board_size"]
    if size not in ([128, 192], [256, 384], [384, 576]) or settings["storage"] not in (
        "npz",
        "mmap",
    ):
        raise ValueError("unsupported storage geometry")
    if not math.isfinite(settings["lease_seconds"]) or settings["lease_seconds"] <= 0:
        raise ValueError("invalid lease")
    g = Geometry(p, tuple(size))
    base = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=base, text=True
    ).strip()
    cfg = {
        k: settings[k]
        for k in ("seed", "windows_per_episode", "storage", "board_size", "layout")
    }
    if "replays" in settings:
        if not web or "actor_sha256" in settings:
            raise ValueError("replay needs verified web inputs")
        cfg["replays"] = [
            {k: r[k] for k in ("source", "trajectory", "split", "seed")}
            for r in settings["replays"]
        ]
    if settings.get("decision_only"):
        if not web or "actor_sha256" not in settings:
            raise ValueError("missing decision reference policy")
        cfg["decision_only"] = True
    if settings.get("test_only"):
        if not web or "actor_sha256" in settings:
            raise ValueError("holdout capture is web reference only")
        cfg["test_only"] = True
    if "actor_sha256" in settings:
        if not web or digest(settings["capture_actor"]) != settings["actor_sha256"]:
            raise ValueError("capture policy identity")
        cfg["actor_sha256"] = settings["actor_sha256"]
    identity = dict(
        schema=SIM_SCHEMA,
        source="web" if web else "synthetic",
        profile=asdict(p),
        config_hash=p.config_hash,
        sim_config_sha=digest(settings["simulator"]),
        pipeline_hash=fingerprint(cfg),
        renderer_version=WEB_RENDERER if web else RENDERER,
        commit=commit,
        stride=stride,
        image_to_world=p.image_to_world(),
        ui_size=UI_SIZE,
        box=g.box,
        windows=windows,
        **cfg,
    )
    identity["identity"] = fingerprint(identity)
    return identity, g


def finalize(root, meta, jobs):
    episodes, checksums = [], {}
    for task in jobs:
        rec = recover(root, task, meta["storage"], meta["identity"])
        if rec is None:
            raise ValueError(f"unverified shard {task['episode_id']}")
        episodes.append(rec["episode"])
        checksums.update(rec["checksums"])
    with atomic_file(root / "episodes.jsonl") as f:
        for ep in episodes:
            f.write(canonical(ep) + b"\n")
    checksums["episodes.jsonl"] = digest(root / "episodes.jsonl")
    splits = {}
    for split in ("train", "val", "test"):
        name = f"splits/{split}.json"
        fold = [e for e in episodes if e["split"] == split]
        atomic_json(root / name, [e["episode_id"] for e in fold])
        checksums[name] = digest(root / name)
        splits[split] = sum(e["windows"] for e in fold)
    atomic_json(
        root / "manifest.json",
        meta
        | dict(
            episodes=len(episodes),
            splits=splits,
            checksums=checksums,
            frames=sum(e["frames"] for e in episodes),
        ),
    )
    verdict = validate(root, building=True)
    with atomic_file(root / "SEALED") as f:
        f.write(verdict["hash"].encode("ascii") + b"\n")
    return verdict


def generate_parallel(settings, windows, workers=None, resume=False, *, control=None):
    start = time.monotonic()
    workers = settings["workers"] if workers is None else workers
    if not 1 <= workers <= 8 or not 1 <= windows <= 100000:
        raise ValueError("choose 1..8 workers and 1..100000 windows")
    meta, g = plan(settings, windows)
    jobs = tasks(
        windows,
        meta["windows_per_episode"],
        meta["seed"],
        test_only=meta.get("test_only", False),
        decision_only=meta.get("decision_only", False),
        replays=meta.get("replays"),
    )
    out = Path(settings["out"]).resolve()
    stage = out.parent / ("." + out.name + ".building")
    out.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(out.parent / ("." + out.name + ".lock")):
        if out.exists():
            raise FileExistsError(f"refusing to replace {out.name}")
        intent = stage / "intent.json"
        if stage.exists():
            if (
                not resume
                or not intent.exists()
                or intent.read_bytes() != canonical(meta)
            ):
                raise ValueError("incompatible staging area or --resume missing")
        else:
            stage.mkdir()
            atomic_json(intent, meta)
        root = stage / "payload"
        for d in (root / "shards", root / "splits", stage / "receipts"):
            d.mkdir(exist_ok=True, parents=True)
        pending = [
            t
            for t in jobs
            if recover(root, t, settings["storage"], meta["identity"]) is None
        ]
        # Reserve the uncompressed upper bound plus labels and temporary buffers.
        reserve = sum(
            (
                4 * t["windows"]
                if meta.get("decision_only") or meta.get("replays")
                else t["windows"] + 3 * math.ceil(t["windows"] / 5)
            )
            * (pixels(g) * 3 + 65536)
            for t in pending
        )
        disk_budget(root, settings["min_free_gib"], reserve)
        stats = run_pool(
            settings, root, meta["identity"], pending, workers, control=control
        )
        t = time.monotonic()
        verdict = finalize(root, meta, jobs)
        stats["seal_seconds"] = time.monotonic() - t
        if out.exists():
            raise FileExistsError(out)
        root.rename(out)
        total = time.monotonic() - start
        done = sum(x["windows"] for x in pending)
        stats.update(
            verdict,
            seconds=total,
            recovered=len(jobs) - len(pending),
            episodes_s=len(pending) / total,
            windows_s=done / total,
            frames_s=verdict["frames"] / total if len(pending) == len(jobs) else None,
            bytes_window=verdict["bytes"] / windows,
            failure_ratio=stats["failures"] / max(1, len(pending) + stats["failures"]),
        )
        atomic_json(stage / "report.json", stats)
        return stats
