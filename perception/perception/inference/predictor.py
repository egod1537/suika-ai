from time import perf_counter

import numpy as np
import torch

from ..adapters.external_observation import view_issue
from ..contracts import UI_KEYS
from ..data.transforms import Geometry, inputs
from ..models.decoder import decode, decode_ui
from .stream import Stream


def sync(device):
    if str(device) == "mps":
        torch.mps.synchronize()


class Predictor:
    def __init__(
        self,
        model,
        profile,
        size,
        device="cpu",
        threshold=0.35,
        ui_threshold=0.65,
        calibrated=False,
    ):
        self.model, self.device = model.to(device).eval(), device
        self.geometry = Geometry(profile, tuple(size))
        self.stream = Stream(profile)
        self.threshold, self.ui_threshold, self.calibrated = (
            threshold,
            ui_threshold,
            calibrated,
        )
        self.timings = {}

    @torch.inference_mode()
    def __call__(self, view):
        p = self.geometry.profile
        issue = view_issue(view, p)
        ui = {
            k: None
            for k in (
                *UI_KEYS,
                "drop_x",
                "can_drop",
                "cooldown_seconds",
                "danger_ratio",
                "cooldown_estimate_ticks",
                "danger_timer_estimate_ticks",
            )
        }
        flags = dict(
            policy_ready=False,
            overflow=False,
            low_confidence=True,
            reason=issue,
            temporal_valid_mask=[False] * 4,
            global_valid={k: False for k in ui},
        )
        obs = {
            "objects": [],
            "global": ui,
            "timestamp": view.timestamp,
            "schema_version": p.schema,
            "profile_id": p.profile_id,
            "validity": flags,
        }
        self.timings = {}
        if issue:
            self.stream.reset()
            return obs
        start = perf_counter()
        frames, times = self.stream.append(view)
        x = inputs(frames, times, self.geometry)
        flags["temporal_valid_mask"] = x["temporal_valid_mask"].tolist()
        batch = {k: v.unsqueeze(0).to(self.device) for k, v in x.items()}
        sync(self.device)
        a = perf_counter()
        output = self.model(**batch)
        sync(self.device)
        b = perf_counter()
        objects, quality = decode(
            output,
            self.geometry,
            self.threshold,
            limit=p.max_objects,
            velocity_valid=len(times) > 1,
        )
        estimates, conf = decode_ui(output["ui"], self.ui_threshold)
        for key, roi in zip(UI_KEYS, p.ui):
            l, t, r, bottom = p.rect(roi)
            if np.ptp(view.rgb[t:bottom, l:r], axis=(0, 1)).max() < 4:
                estimates[key] = None
                conf[key] = 0.0
                if key == "current_type":
                    estimates["drop_x"] = None
        ui.update(estimates)
        flags.update(quality, ui_confidence=conf)
        c = perf_counter()
        obs["objects"] = self.stream.tracker.update(objects, view.timestamp)
        if (
            view.last_drop_time is not None
            and 0 <= view.last_drop_time <= view.timestamp
        ):
            ui["cooldown_estimate_ticks"] = max(
                0, p.cooldown - round((view.timestamp - view.last_drop_time) * p.hz)
            )
        if view.danger_indicator is not True:
            self.stream.danger_since = None
        elif self.stream.danger_since is None:
            self.stream.danger_since = view.timestamp
        if view.danger_indicator is not None:
            ui["danger_timer_estimate_ticks"] = (
                round((view.timestamp - self.stream.danger_since) * p.hz)
                if view.danger_indicator
                else 0
            )
        flags["global_valid"] = {k: v is not None for k, v in ui.items()}
        flags["policy_ready"] = (
            self.calibrated
            and len(times) == 4
            and not any(quality.values())
            and ui["gameplay_state"] == "playing"
            and ui["current_type"] is not None
            and ui["next_type"] is not None
        )
        self.timings = dict(
            preprocess=a - start,
            forward=b - a,
            decode=c - b,
            tracking=perf_counter() - c,
        )
        return obs
