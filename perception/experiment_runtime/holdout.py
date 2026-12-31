"""Resolve a locked web measurement from registered immutable inputs only."""

import json
from contextlib import closing

import torch

from perception.data.dataset import WindowDataset
from perception.data.schemas import digest
from perception.data.validate import tasks
from perception.inference.motion import MotionHead
from perception.inference.web_panel import is_web
from perception.training.checkpoint import inference_model

from .paths import confined, run_dir
from .store import Store


def check_partition(ds, previous, exp):
    """Episode names are local to a dataset. Compare actual seeds across roots."""
    m = ds.manifest
    expected = tasks(
        exp["n"] * exp["per"], exp["per"], exp["collection_seed"], test_only=True
    )
    rows = [
        json.loads(row) for row in ds.checked("episodes.jsonl").read_text().splitlines()
    ]
    if (
        m.get("test_only") is not True
        or m["seed"] != exp["collection_seed"]
        or m["splits"] != dict(train=0, val=0, test=exp["n"] * exp["per"])
        or not is_web(ds.profile)
        or ds.profile != previous.profile
        or m["layout"] != previous.manifest["layout"]
        or m["board_size"] != previous.manifest["board_size"]
        or rows != ds.episodes
        or len(rows) != len(expected)
        or any(
            r[k] != v for r, e in zip(rows, expected, strict=True) for k, v in e.items()
        )
    ):
        raise ValueError("unexpected locked camera observations")
    source = {
        json.loads(x)["seed"]
        for x in previous.checked("episodes.jsonl").read_text().splitlines()
    }
    test = {r["seed"] for r in rows}
    if len(test) != exp["n"] or source & test or ds.hash == previous.hash:
        raise ValueError("overlapping source and test episodes")


def parent(db, aid, kind, sha):
    meta = db.artifact(aid)
    if (
        meta["kind"] != kind
        or meta["hash"] != sha
        or db.job(meta["job"])["state"] != "succeeded"
    ):
        raise ValueError("source artifact mismatch")
    path = confined(run_dir(meta["job"]), meta["path"])
    if digest(path) != sha:
        raise ValueError("source checksum mismatch")
    return path, meta["job"]


def frozen(c, exp):
    s = exp["motion"]
    if exp["split"] != "test_locked" or s["train"] or s["fit_device"] != "cpu":
        raise ValueError("read-only measurement")
    pins = exp["frozen"]
    with closing(Store(readonly=True)) as db:
        model_path, job = parent(
            db, c.req.checkpoint_id, "motion-model", pins["motion"]
        )
        upstream = db.request(job)
        detector_path, _ = parent(
            db, upstream.checkpoint_id, "vision-model", pins["detector"]
        )
        original, _ = parent(db, upstream.dataset_id, "vision-dataset", pins["source"])
    if model_path != c.input("checkpoint"):
        raise ValueError("unregistered motion model")
    file = torch.load(model_path, map_location="cpu", weights_only=True)
    if (
        file["identity"]
        != dict(
            schema="motion-patches-v1",
            dataset=pins["source"],
            detector=pins["detector"],
        )
        or (file["settings"] | dict(train=False, fit_device="cpu")) != s
    ):
        raise ValueError("different motion model or preprocessing")
    head = MotionHead(s)
    head.load_state_dict(file["model"], strict=True)
    if any(not torch.isfinite(v).all() for v in head.parameters()):
        raise ValueError("nonfinite motion model")
    model, p, state = inference_model(detector_path, "cpu")
    if state["identity"]["dataset_hash"] != pins["source"]:
        raise ValueError("detector source mismatch")
    size = state["baseline"]["size"]
    previous = WindowDataset(original.parent, "train", size)
    ds = WindowDataset(c.input("dataset").parent, "test", size)
    if ds.profile != p:
        raise ValueError("detector profile mismatch")
    check_partition(ds, previous, exp)
    return model, p, state, ds, head.to(s["inference_device"]).eval()
