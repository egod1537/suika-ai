import json
from pathlib import Path

import yaml

from ..adapters.external_observation import PublicView
from ..data.dataset import WindowDataset
from ..inference.predictor import Predictor
from .checkpoint import inference_model
from .metrics import Metrics


def evaluate(
    model,
    ds,
    baseline,
    device,
    thresholds=(0.01, 0.025, 0.05),
    small=0.05,
    stop=lambda: False,
):
    if not len(ds):
        raise ValueError("evaluation split has no complete windows")
    predictor = Predictor(
        model,
        ds.profile,
        ds.geometry.size,
        device,
        baseline["threshold"],
        baseline["ui_threshold"],
        calibrated=baseline.get("calibrated", False),
        panel=baseline.get("panel", "auto"),
        refine=baseline.get("refine", False),
        source_size=ds.manifest.get("board_size", (384, 576)),
    )
    metrics = [Metrics(ds.profile, t, small) for t in thresholds]
    session = None
    previous = None
    for i in range(len(ds)):
        if stop():
            return []
        window = ds.raw(i)
        meta = window[-1][1]
        new_clip = session != meta["episode_id"] or (
            ds.packed and previous != meta["frame_index"] - 1
        )
        seq = window if new_clip else window[-1:]
        if new_clip:
            predictor.stream.reset()
            for metric in metrics:
                metric.last = {}
        previous = meta["frame_index"] if ds.packed else None
        session = meta["episode_id"]
        for frame, m in seq:
            obs = (
                predictor.from_regions(frame, m["timestamp"], session)
                if ds.packed
                else predictor(
                    PublicView(frame, m["timestamp"], session, ds.profile.profile_id)
                )
            )
        for metric in metrics:
            metric.add(meta, obs, ds.geometry)
    return [m.report() for m in metrics]


def evaluate_file(checkpoint, dataset, split, device, config):
    model, p, state = inference_model(checkpoint, device)
    baseline = dict(state["baseline"])
    settings = yaml.safe_load(Path(config).read_text())
    baseline.update(
        threshold=settings["confidence"],
        ui_threshold=settings["ui_confidence"],
        panel=settings.get("panel", "auto"),
        calibrated=settings.get("calibrated", False),
        refine=settings.get("refine", False),
    )
    ds = WindowDataset(dataset, split, baseline["size"])
    from dataclasses import asdict

    if json.dumps(asdict(p), sort_keys=True) != json.dumps(
        asdict(ds.profile), sort_keys=True
    ):
        raise ValueError(
            "evaluation requires compatible class and calibration metadata"
        )
    return dict(
        source=ds.manifest["source"],
        split=split,
        dataset_hash=ds.hash,
        metrics=evaluate(
            model,
            ds,
            baseline,
            device,
            settings["center_thresholds"],
            settings["small_radius_normalized"],
        ),
    )


def validation_loss(model, ds, batch, device, base, limit=None, stop=lambda: False):
    from collections import Counter

    import torch
    from torch.utils.data import DataLoader, Subset

    from ..data.collate import batch_to
    from ..models.loss import losses

    model.eval()
    sums = Counter()
    subset = Subset(ds, range(min(limit or len(ds), len(ds))))
    with torch.inference_mode():
        for sample in DataLoader(subset, batch_size=batch):
            if stop():
                return None
            x, y = batch_to(sample, device)
            total, parts = losses(model(**x), y, base["loss"])
            sums.update(
                {k: v * len(x["board"]) for k, v in (parts | {"total": total}).items()}
            )
    return {k: float(v) / len(subset) for k, v in sums.items()}


def validation_report(model, ds, base, device, batch, stop):
    """Score the same forward pass as the validation loss, with no label inputs."""
    from collections import Counter

    import torch
    from torch.utils.data import DataLoader

    from ..data.collate import batch_to
    from ..models.decoder import decode, decode_ui
    from ..models.loss import losses
    from ..models.tracker import Tracker

    model.eval()
    metric = Metrics(ds.profile, 0.025)
    sums = Counter()
    idx = 0
    last = None
    with torch.inference_mode():
        for sample in DataLoader(ds, batch_size=batch):
            if stop():
                return None, None
            x, y = batch_to(sample, device)
            logits = model(**x)
            total, parts = losses(logits, y, base["loss"])
            sums.update(
                {k: v * len(x["board"]) for k, v in (parts | {"total": total}).items()}
            )
            cpu = batch_to(logits, "cpu")
            for j in range(len(x["board"])):
                meta = ds.raw(idx)[-1][1]
                if last != (meta["episode_id"], meta["frame_index"] - 1):
                    tracker = Tracker(ds.profile)
                    metric.last = {}
                last = (meta["episode_id"], meta["frame_index"])
                out = {k: v[j : j + 1] for k, v in cpu.items() if k != "ui"}
                objects, flags = decode(
                    out, ds.geometry, base["threshold"], ds.profile.max_objects
                )
                ui, _ = decode_ui(
                    {k: v[j : j + 1] for k, v in cpu["ui"].items()},
                    base["ui_threshold"],
                )
                obs = {
                    "objects": tracker.update(objects, meta["timestamp"]),
                    "global": ui,
                    "validity": flags,
                }
                metric.add(meta, obs, ds.geometry)
                idx += 1
    return metric.report(), {k: float(v) / len(ds) for k, v in sums.items()}
