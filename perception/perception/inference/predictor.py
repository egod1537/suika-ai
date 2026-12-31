from time import perf_counter

import numpy as np
import torch

from ..adapters.external_observation import PublicView, view_issue
from ..contracts import SIM_SCHEMA, UI_KEYS
from ..data.regions import Regions, extract
from ..data.transforms import Geometry, inputs
from ..models.decoder import decode, decode_ui
from . import web_panel
from .panel import recognize
from .refine import fit_circles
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
        panel="auto",
        source_size=(384, 576),
        refine=False,
        confidence_map=None,
        digit_weights=None,
    ):
        self.model, self.device = model.to(device).eval(), device
        self.geometry = Geometry(profile, tuple(size))
        self.refine = refine
        self.confidence_map = confidence_map
        if confidence_map is not None and (
            len(confidence_map) != 10 or any(not 0 <= z <= 1 for z in confidence_map)
        ):
            raise ValueError("invalid confidence bins")
        self.camera_geometry = Geometry(profile, tuple(source_size))
        if panel not in ("auto", "cnn", "template", "web"):
            raise ValueError("unknown UI reader")
        self.web = panel in ("web", "auto") and web_panel.is_web(profile)
        if panel == "web" and not self.web:
            raise ValueError("wrong camera for web panel")
        self.templates = (
            panel != "cnn"
            and profile.schema == SIM_SCHEMA
            and profile.profile_id.startswith("instrument-1-")
        )
        self.score_reader = None
        if digit_weights is not None:
            from .web_score import ScoreReader

            if not self.web:
                raise ValueError("digit classifier requires its web profile")
            self.score_reader = ScoreReader(digit_weights)
        self.stream = Stream(profile)
        self.threshold, self.ui_threshold, self.calibrated = (
            threshold,
            ui_threshold,
            calibrated,
        )
        self.timings = {}

    @torch.inference_mode()
    def __call__(self, view):
        start = perf_counter()
        p = self.geometry.profile
        issue = view_issue(view, p)
        regions = None
        if issue is None and p.schema == SIM_SCHEMA:
            regions = extract(view.rgb, self.camera_geometry)
        return self._predict(view, regions, issue, start)

    @torch.inference_mode()
    def from_regions(self, frame, timestamp, session, *, saved_cue=False):
        """Offline crops only. Never accepts a label or a simulator object."""
        start = perf_counter()
        if (
            not isinstance(frame, Regions)
            or frame.board.dtype != np.uint8
            or frame.ui.dtype != np.uint8
            or frame.board.ndim != 3
            or frame.board.shape[2] != 3
            or frame.ui.ndim != 4
            or frame.ui.shape[0] != 4
            or frame.ui.shape[-1] != 3
            or not np.isfinite(timestamp)
            or timestamp < 0
            or not session
        ):
            raise ValueError("invalid calibrated regions")
        view = PublicView(
            frame.board, timestamp, session, self.geometry.profile.profile_id
        )
        return self._predict(view, frame, None, start, saved_cue=saved_cue)

    def _predict(self, view, regions, issue, start, *, saved_cue=False):
        p = self.geometry.profile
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
        frames, times = self.stream.append(view, regions)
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
        if self.refine and regions is not None:
            l, _, r, _ = p.rect(p.board)
            fit_circles(objects, regions.board, 2 * regions.board.shape[1] / (r - l))
        # Only the calibrated instrument profile has a known empty center patch.
        # Cooldown and an empty panel are different public observations.
        if (
            p.schema == SIM_SCHEMA
            and regions is not None
            and p.profile_id.startswith("instrument-1-")
        ):
            current = regions.ui[0]
            center = current[round(current.shape[0] * 80 / 192), current.shape[1] // 2]
            if (
                np.linalg.norm(
                    center.astype(np.float32) - current[2, 2].astype(np.float32)
                )
                < 32
            ):
                estimates["current_type"] = None
                conf["current_type"] = 0.0
        self.cnn_ui = dict(estimates)
        if self.web:
            web_panel.check_panel(
                regions.ui, estimates, conf, view.rgb, saved_cue=saved_cue
            )
        if self.score_reader is not None:
            estimates["score"], conf["score"] = self.score_reader(regions.ui[2])
        if self.templates:
            estimates, conf = recognize(regions.ui, p)
        for index, (key, roi) in enumerate(zip(UI_KEYS, p.ui)):
            if regions is None:
                l, t, r, bottom = p.rect(roi)
                crop = view.rgb[t:bottom, l:r]
            else:
                crop = regions.ui[index]
            if np.ptp(crop[::4, ::4], axis=(0, 1)).max() < 4:
                estimates[key] = None
                conf[key] = 0.0
                if key == "gameplay_state":
                    estimates["can_drop"] = None
                if key == "current_type":
                    estimates["drop_x"] = None
        if self.web and web_panel.result_screen(view.rgb):
            estimates.update(
                gameplay_state="game_over",
                can_drop=False,
                current_type=None,
                drop_x=None,
            )
            conf.update(gameplay_state=1.0, can_drop=1.0, current_type=0.0, drop_x=0.0)
        ui.update(estimates)
        if (
            self.web
            and not objects
            and ui["can_drop"]
            and web_panel.empty(regions.board)
        ):
            quality["low_confidence"] = False
        if self.templates and not objects and regions is not None:
            from ..adapters.display import BOARD

            # Certified exact display background is an observable empty board.
            # A dark or corrupted frame must still abstain.
            if np.array_equal(regions.board[0, 0], BOARD) and np.all(
                regions.board == regions.board[0, 0]
            ):
                quality["low_confidence"] = False
        if self.confidence_map is not None:
            for obj in objects:
                raw = obj["confidence"]
                obj["raw_confidence"] = raw
                obj["confidence"] = self.confidence_map[min(9, int(raw * 10))]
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
        complete = p.schema != SIM_SCHEMA or (
            ui["can_drop"] is True and ui["drop_x"] is not None
        )
        if not complete and p.schema == SIM_SCHEMA and ui["can_drop"] is None:
            flags["reason"] = "unreadable_state"
        flags["policy_ready"] = (
            self.calibrated
            and complete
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
