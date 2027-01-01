import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

from ..adapters.external_observation import PublicView
from ..adapters.policy_state import policy_state
from ..data.dataset import WindowDataset
from ..training.checkpoint import inference_model
from .predictor import Predictor


def _live(config, p):
    from ..adapters.display import Display
    from ..data.provider_simulator import simulator

    settings = yaml.safe_load(Path(config).read_bytes())
    env, observed = simulator(settings)
    if observed != p:
        raise ValueError("camera calibration mismatch")
    display = Display(p)
    rng = random.Random(232)
    episode = 0
    while True:
        env.reset(186742 + episode)
        # Fixed calibration seeds separate from all training/evaluation seeds.
        for _ in range(18):
            env.step(rng.randrange(p.action_bins))
            if env.is_finished():
                break
        while not env.is_finished():
            for _ in range((p.hz + 29) // 30):
                if not env.decision_active():
                    env.begin_decision(rng.randrange(p.action_bins))
                env.tick()
                if env.is_finished():
                    break

            def read():
                state = env.frame_state()
                rgb, _ = display.render(state)
                return PublicView(
                    rgb, state["total_ticks"] / p.hz, f"camera-{episode}", p.profile_id
                )

            yield read
        episode += 1


def benchmark(
    checkpoint, dataset, device, repeats=30, warmup=10, *, live_config=None, refine=None
):
    model, p, state = inference_model(checkpoint, device)
    base = state["baseline"]
    ds = WindowDataset(dataset, "val", base["size"])
    if ds.profile != p or not len(ds):
        raise ValueError("benchmark needs matching nonempty validation dataset")
    options = state.get("inference", {})
    use_fit = options.get("refine", False) if refine is None else refine
    predictor = Predictor(
        model,
        p,
        base["size"],
        device,
        options.get("threshold", base["threshold"]),
        base["ui_threshold"],
        calibrated=options.get("calibrated", False),
        panel=options.get("panel", "auto"),
        source_size=ds.manifest.get("board_size", (384, 576)),
        refine=use_fit,
    )
    camera = _live(live_config, p) if live_config else None
    times = {}
    rss = metal = 0
    proc = psutil.Process()
    for i in range(warmup + repeats):
        if camera:
            read = next(camera)
            start = time.perf_counter()
            view = read()
            captured = time.perf_counter()
            obs = predictor(view)
        else:
            frame, metadata = ds.raw(i % len(ds))[-1]
            start = captured = time.perf_counter()
            if ds.packed:
                obs = predictor.from_regions(
                    frame, metadata["timestamp"], metadata["episode_id"]
                )
            else:
                obs = predictor(
                    PublicView(
                        frame,
                        metadata["timestamp"],
                        metadata["episode_id"],
                        p.profile_id,
                    )
                )
        a = time.perf_counter()
        policy_state([obs], p)
        end = time.perf_counter()
        rss = max(rss, proc.memory_info().rss)
        if device == "mps":
            metal = max(metal, torch.mps.driver_allocated_memory())
        if not predictor.timings:
            raise ValueError("invalid benchmark observation")
        if i >= warmup:
            row = predictor.timings | dict(adapter=end - a, total=end - start)
            if camera:
                row["capture"] = captured - start
            for k, v in row.items():
                times.setdefault(k, []).append(1000 * v)
    percentiles = {
        k: dict(
            zip(
                ("p50", "p95", "p99"),
                map(float, np.percentile(v, [50, 95, 99])),
                strict=True,
            )
        )
        for k, v in times.items()
    }
    return dict(
        source=ds.manifest["source"],
        device=device,
        batch=1,
        samples=repeats,
        capture_ms=percentiles.get("capture"),
        input="live independent simulator display"
        if camera
        else ("in-memory RGB crops" if ds.packed else "in-memory RGB"),
        size=base["size"],
        refine=use_fit,
        ms=percentiles,
        within_33ms=float(np.mean(np.asarray(times["total"]) <= 1000 / 30)),
        within_40ms=float(np.mean(np.asarray(times["total"]) <= 40)),
        fps=1000 / np.mean(times["total"]),
        parameters=sum(v.numel() for v in model.parameters()),
        peak_sampled_rss=rss,
        peak_sampled_metal_driver=metal if device == "mps" else None,
    )
