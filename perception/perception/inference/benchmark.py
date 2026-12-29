import time

import numpy as np
import psutil
import torch

from ..adapters.external_observation import PublicView
from ..adapters.policy_state import policy_state
from ..data.dataset import WindowDataset
from ..training.checkpoint import inference_model
from .predictor import Predictor


def benchmark(checkpoint, dataset, device, repeats=30, warmup=5):
    model, p, state = inference_model(checkpoint, device)
    base = state["baseline"]
    ds = WindowDataset(dataset, "val", base["size"])
    if ds.profile != p or not len(ds):
        raise ValueError("benchmark needs matching nonempty validation dataset")
    predictor = Predictor(
        model, p, base["size"], device, base["threshold"], base["ui_threshold"]
    )
    frame, _ = ds.raw(0)[-1]
    times = {}
    rss = 0
    metal = 0
    for i in range(warmup + repeats):
        start = time.perf_counter()
        obs = predictor(PublicView(frame, i / 30, "benchmark", p.profile_id))
        a = time.perf_counter()
        policy_state([obs], p)
        end = time.perf_counter()
        rss = max(rss, psutil.Process().memory_info().rss)
        if device == "mps":
            metal = max(metal, torch.mps.driver_allocated_memory())
        if i >= warmup:
            for k, v in (
                predictor.timings | dict(adapter=end - a, total=end - start)
            ).items():
                times.setdefault(k, []).append(1000 * v)
    return dict(
        source=ds.manifest["source"],
        device=device,
        batch=1,
        samples=repeats,
        capture_ms=None,
        input="in-memory RGB",
        size=base["size"],
        ms={
            k: dict(zip(("p50", "p95", "p99"), np.percentile(v, [50, 95, 99])))
            for k, v in times.items()
        },
        fps=1000 / np.mean(times["total"]),
        parameters=sum(p.numel() for p in model.parameters()),
        peak_sampled_rss=rss,
        peak_sampled_metal_driver=metal if device == "mps" else None,
    )
