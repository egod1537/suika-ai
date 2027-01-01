"""Causal motion sensitivity on sealed validation crops only.

No reconstruction data reaches the sensor or the public action path. The scorer
builds its own matched reference using the saved, separately verified schedule.
"""

import math
from contextlib import closing

import numpy as np
import torch

from perception.data.provider_web import capture_actor
from perception.inference.motion import History, MotionHead, infer
from planning.public_state import MOTION

from .holdout import parent
from .store import Store


def load(e, ds):
    pins = e["dynamics"]
    if (
        ds.hash != pins["observations"]
        or ds.manifest.get("actor_sha256") != pins["capture_sha"]
        or e["split"] != "val"
    ):
        raise ValueError("different decision images")
    with closing(Store(readonly=True)) as db:
        model_path, owner = parent(db, pins["head"], "motion-model", pins["hash"])
        capture_path, _ = parent(db, pins["capture"], "actor", pins["capture_sha"])
        req = db.request(owner)
        parent(db, req.dataset_id, "vision-dataset", e["source"])
        parent(db, req.checkpoint_id, "vision-model", e["detector"])
        if req.config_id != "nm-p03":
            raise ValueError("expected the frozen four-frame motion head")
    model = torch.load(model_path, map_location="cpu", weights_only=True)
    settings = model["settings"]
    if (
        model["identity"]
        != dict(schema="motion-patches-v1", dataset=e["source"], detector=e["detector"])
        or settings["stride"] != 2
        or settings["history"] != 4
        or not settings["acceleration"]
    ):
        raise ValueError("different motion model")
    head = MotionHead(settings)
    head.load_state_dict(model["model"], strict=True)
    if not all(torch.isfinite(t).all() for t in head.parameters()):
        raise ValueError("non-finite motion model")
    actor = capture_actor(
        dict(capture_actor=capture_path, actor_sha256=pins["capture_sha"]), ds.profile
    )
    return head.eval(), settings, actor


def channels(rows, capacity):
    """Public motion only, in physical units. Unknown and zero remain distinct."""
    if len(rows) > capacity:
        raise ValueError("motion overflow")
    data = np.zeros((capacity, len(MOTION)), np.float32)
    known = np.zeros_like(data, bool)
    for i, fields in enumerate(rows):
        theta = fields.get("theta")
        if theta is not None:
            data[i, :2] = math.sin(theta), math.cos(theta)
            known[i, :2] = True
        for j, k in enumerate(MOTION[2:], 2):
            v = fields.get(k)
            if v is not None:
                data[i, j] = v
                known[i, j] = True
    if not np.isfinite(data).all():
        raise ValueError("non-finite motion field")
    return data, known


def reference_motion(frame, capacity):
    rows = []
    for body in frame["objects"]:
        if body["visible_fraction"] <= 0 or not body["regression_valid"]:
            continue
        d = {}
        if body["angle_visible"]:
            d["theta"] = body["angle"]
        if body["angular_valid"]:
            d.update(omega=body["omega"], alpha=body["alpha"])
        if body["linear_valid"]:
            d.update(ax=body["ax"], ay=body["ay"])
        rows.append(d)
    return channels(rows, capacity)


def estimated_motion(objects, observations, capacity):
    # policy_state orders estimates by the causal track number within a frame.
    entries = [
        (o["track_id"], item.estimates.get("direct", {}))
        for o, item in zip(objects, observations, strict=True)
    ]
    if len({t for t, _ in entries}) != len(entries):
        raise ValueError("duplicate track")
    return channels([v for _, v in sorted(entries)], capacity)


def causal(net, frames, session, head, settings, saved_cue):
    if len(frames) != 4:
        raise ValueError("expect a single four-frame window")
    net.stream.reset()
    profile = net.geometry.profile
    sequence = History(settings, profile)
    for crop, t in frames:
        obs = net.from_regions(crop, t, session, saved_cue=saved_cue)
        items = sequence.update(crop.board, obs["objects"], t, pixels=True)
    infer(head, settings, items, "cpu")
    return obs, estimated_motion(obs["objects"], items, profile.max_objects)


def coverage(packed):
    report = {}
    for name in ("estimate", "reference"):
        mask = np.asarray(packed[name + "_object_mask"])
        visible = np.asarray(packed[name + "_motion_valid"])
        if (
            visible.shape != (*mask.shape, len(MOTION))
            or (visible & ~mask[..., None]).any()
        ):
            raise ValueError("motion channel on padding")
        report[name] = dict(
            objects=int(mask.sum()),
            valid=dict(zip(MOTION, visible.sum((0, 1)).tolist(), strict=True)),
        )
    return report
