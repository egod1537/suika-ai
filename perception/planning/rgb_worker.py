"""Minimal zip entry point. No repository, side channels, labels or control API."""

import importlib.util
import json
import mmap
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

FORBIDDEN = (
    "merge_sim",
    "planning.search",
    "planning.study_search",
    "planning.study_eval",
    "planning.study_rollout",
    "planning.cycles",
    "planning.curriculum",
    "planning.teacher_data",
    "planning.strategy_audit",
    "planning.train_utils",
    "planning.ppo",
    "planning.study_film",
    "planning.state",
    "planning.noise",
    "planning.jobs",
    "perception.data.provider_web",
    "perception.data.motion",
    "planning.rollout",
    "planning.evaluation",
    "planning.learning",
    "perception.training",
    "perception.adapters.simulator",
    "experiment_runtime",
)


def verify():
    for name in FORBIDDEN:
        if name in sys.modules or importlib.util.find_spec(name) is not None:
            raise RuntimeError("privileged module present in inference environment")


def memory(device, torch):
    if device != "mps":
        return {}
    return {
        k: int(getattr(torch.mps, k)())
        for k in (
            "current_allocated_memory",
            "driver_allocated_memory",
            "recommended_max_memory",
        )
    }


def emit(**data):
    print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


def main():
    if not sys.flags.isolated or not sys.flags.no_site:
        raise RuntimeError("launch as an isolated inference archive")
    libs, weight_fd, checksum, device, rgb_fd = sys.argv[1:]
    sys.path.append(libs)  # Only installed dependencies. No .pth or editable checkouts.
    verify()
    import numpy as np
    import torch

    from planning.proposal import PublicView, load_bundle

    torch.set_num_threads(2 if device == "cpu" else 1)
    torch.set_num_interop_threads(1)
    if device == "mps":
        if (
            not torch.backends.mps.is_available()
            or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        ):
            raise RuntimeError("native MPS unavailable")
        torch.mps.set_per_process_memory_fraction(0.4)
    with os.fdopen(int(weight_fd), "rb") as f:
        proposer = load_bundle(f, checksum, device)
    # This transport carries frames only and cannot confirm executed waits.
    if getattr(proposer.actor.spec, "wait_ticks", ()):
        raise ValueError("wait proposals require the public acknowledgement API")
    profile = proposer.camera
    w, h = profile.viewport
    if (w, h) != (1920, 1080):
        raise ValueError("uncalibrated dimensions")
    size = 4 * h * w * 3
    region = mmap.mmap(int(rgb_fd), size, access=mmap.ACCESS_READ)
    os.close(int(rgb_fd))
    arrays = np.ndarray((4, h, w, 3), np.uint8, buffer=region)
    verify()
    emit(
        ready=True,
        profile=profile.profile_id,
        unavailable=list(FORBIDDEN),
        device=device,
        memory=memory(device, torch),
    )
    # The parent updates a fixed-size read-only pixel mapping, then writes
    # exactly four capture times. There is no pickle, RPC or environment state.
    header = struct.Struct("!4d")
    # The scheduler reserves two CPU threads. Crop and torch phases never overlap.
    pool = ThreadPoolExecutor(max_workers=2)
    while True:
        raw = sys.stdin.buffer.read(header.size)
        if not raw:
            break
        times = header.unpack(raw)
        frames = [
            PublicView(rgb, t, "rgb", profile.profile_id, dpr=profile.dpr)
            for rgb, t in zip(arrays, times, strict=True)
        ]
        action = proposer.propose(frames, now=times[-1], crop_map=pool.map)
        obs = proposer.observation
        verify()
        emit(
            proposal=action.as_dict(),
            timing=proposer.timings,
            objects=len(obs["objects"]) if obs else None,
            phase=obs["global"]["gameplay_state"] if obs else None,
            predicted_ui=obs["global"] if obs else None,
            flags=obs["validity"] if obs else None,
            memory=memory(device, torch),
        )
    pool.shutdown(wait=True)
    verify()


if __name__ == "__main__":
    main()
