"""Measure the actual operator shapes and run a CPU-only train-split overfit."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from perception.data.dataset import WindowDataset
from perception.data.schemas import write_json
from perception.models.model import PerceptionModel
from perception.training.train import config_at, configure, preflight


def count(profile):
    model = PerceptionModel(profile).eval()
    macs = 0

    def hook(layer, args, result):
        nonlocal macs
        if isinstance(layer, torch.nn.Conv2d):
            kx, ky = layer.kernel_size
            macs += result.numel() * kx * ky * layer.in_channels // layer.groups
        elif isinstance(layer, torch.nn.Linear):
            macs += result.numel() * layer.in_features

    handles = [m.register_forward_hook(hook) for m in model.modules()]
    sizes = {}
    for w, h in [(128, 192), (256, 384), (384, 576)]:
        macs = 0
        with torch.no_grad():
            out = model(
                torch.zeros(1, 4, 3, h, w),
                torch.zeros(1, 4, 3, 32, 96),
                torch.zeros(1, 4),
                torch.ones(1, 4, dtype=torch.bool),
            )
        sizes[str(w)] = {
            "macs": macs,
            "heatmap": list(out["class_center_logits"].shape),
        }
    for handle in handles:
        handle.remove()
    return {"parameters": sum(v.numel() for v in model.parameters()), "sizes": sizes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_actual_cpu.yaml")
    ap.add_argument("--out", default="runtime/runs/overfit")
    args = ap.parse_args()
    config, baseline = config_at(args.config)
    if config["device"] != "cpu":
        ap.error("desktop CPU diagnostics only")
    configure("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    ds = WindowDataset(
        config["dataset"], "train", baseline["size"], cache_root=config.get("cache")
    )
    result = count(ds.profile)
    result["dataset_hash"] = ds.hash
    print(result, flush=True)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    result["overfit"] = preflight(ds, baseline, config, out, lambda: False)
    write_json(out / "probe.json", result)
    print(result["overfit"])


if __name__ == "__main__":
    main()
