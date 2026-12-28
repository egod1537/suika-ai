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
    )
    metrics = [Metrics(ds.profile, t, small) for t in thresholds]
    session = None
    for i in range(len(ds)):
        if stop():
            return []
        window = ds.raw(i)
        meta = window[-1][1]
        seq = window if session != meta["episode_id"] else window[-1:]
        session = meta["episode_id"]
        for frame, m in seq:
            obs = predictor(
                PublicView(frame, m["timestamp"], session, ds.profile.profile_id)
            )
        for metric in metrics:
            metric.add(meta, obs, ds.geometry)
    return [m.report() for m in metrics]


def evaluate_file(checkpoint, dataset, split, device, config):
    model, p, state = inference_model(checkpoint, device)
    baseline = dict(state["baseline"])
    settings = yaml.safe_load(Path(config).read_text())
    baseline.update(
        threshold=settings["confidence"], ui_threshold=settings["ui_confidence"]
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
