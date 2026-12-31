"""Training-side telemetry. The supervisor independently monitors host and process memory."""

import json
import os
import time

import psutil
import torch
from torch.utils.data import DataLoader, Subset

from ..data.schemas import write_json


def worker_init(_):
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def batches(ds, indices, batch, workers, gen):
    options = {}
    if workers:
        options = dict(
            prefetch_factor=1,
            multiprocessing_context="spawn",
            worker_init_fn=worker_init,
            persistent_workers=False,
        )
    return DataLoader(
        Subset(ds, indices),
        batch_size=batch,
        num_workers=workers,
        pin_memory=False,
        generator=gen,
        **options,
    )


def device_memory(device):
    if device != "mps":
        return {}
    try:
        return {
            k: int(getattr(torch.mps, k)())
            for k in (
                "current_allocated_memory",
                "driver_allocated_memory",
                "recommended_max_memory",
            )
        }
    except Exception as exc:
        raise RuntimeError("device telemetry unavailable") from exc


class Progress:
    def __init__(self, output, device):
        self.output, self.device = output, device
        self.start = time.perf_counter()
        self.last = self.printed = -1e6
        self.values = dict(
            stage=os.getenv("PERCEPTION_STAGE", "cpu"),
            phase="initializing",
            epoch=0,
            step=0,
            queue_depth=0,
            eta=None,
            samples_s=0.0,
        )
        self.send(force=True)

    def send(self, force=False, **updates):
        self.values.update(updates)
        now = time.perf_counter()
        if not force and now - self.last < 10:
            return
        if self.device == "mps" and os.getppid() != int(
            os.environ["PERCEPTION_PARENT_PID"]
        ):
            raise InterruptedError("supervisor is gone")
        data = (
            self.values
            | dict(
                pid=os.getpid(),
                at=time.time(),
                elapsed=now - self.start,
                rss=psutil.Process().memory_info().rss,
                latest="latest.pt" if (self.output / "latest.pt").exists() else None,
            )
            | device_memory(self.device)
        )
        write_json(self.output / "trainer.json", data)
        with (self.output / "progress.jsonl").open("a") as f:
            f.write(json.dumps(data, allow_nan=False) + "\n")
        if now - self.printed >= 30:
            print(json.dumps(data, allow_nan=False), flush=True)
            self.printed = now
        self.last = now


def queue_depth(iterator, workers):
    if not workers:
        return 0
    # qsize() isn't supported by macOS multiprocessing. Use an outstanding
    # prefetch count, not an estimate of how many batches are ready on the GPU.
    return int(getattr(iterator, "_tasks_outstanding", 0))


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


class Timing:
    def __init__(self, device):
        self.device = device
        self.reset()

    def reset(self):
        sync(self.device)
        self.start = time.perf_counter()
        self.samples = self.steps = 0
        self.wait = self.compute = self.write = 0.0

    def report(self):
        sync(self.device)
        t = max(1e-6, time.perf_counter() - self.start)
        return dict(
            samples_per_second=self.samples / t,
            steps_per_second=self.steps / t,
            samples=self.samples,
            steps=self.steps,
            seconds=t,
            step_ms=1000 * t / max(1, self.steps),
            io_wait_s=self.wait,
            io_wait_ratio=self.wait / t,
            forward_backward_submit_s=self.compute,
            checkpoint_s=self.write,
        )
