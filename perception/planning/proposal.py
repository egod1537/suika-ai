"""Public inference API. Only RGB, capture times and calibration cross this boundary."""

import hashlib
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from perception.adapters.external_observation import PublicView, view_issue
from perception.adapters.policy_state import policy_state
from perception.contracts import SIM_SCHEMA, Profile
from perception.data.regions import extract
from perception.inference.predictor import Predictor, sync
from perception.inference.web_panel import is_web
from perception.models.model import PerceptionModel

from .policy import (
    V2,
    WEB_VERSION,
    Actor,
    distribution,
    pack,
    spec_from_dict,
    tensor_inputs,
)
from .public_state import preprocessing_hash, visible

FORMAT = "rgb-actor-v1"
STUDY_FORMAT = "rgb-actor-v2"
MAX_AGE_S = 0.25


@dataclass(frozen=True)
class ActionProposal:
    profile_id: str
    policy_id: str
    observation_timestamp: float | None
    action_type: Literal["none", "drop", "wait"] = "none"
    action_bin: int | None = None
    normalized_x: float | None = None
    world_x: float | None = None
    screen_x: float | None = None
    wait_ticks: int | None = None
    confidence: float | None = None  # probability of the chosen action
    observation_confidence: float | None = None  # required UI confidence
    valid_until: float | None = None
    policy_ready: bool = False
    rejection_reason: str | None = None
    schema_version: str = "proposal-v1"

    def as_dict(self):
        return asdict(self)


def decoder(spec):
    contract = dict(
        type="drop",
        bins=spec.actions,
        epsilon=spec.epsilon,
        origin="bottom-left",
        wait=False,
    )
    if spec.version == V2:
        contract.update(
            bins=512,
            wait=bool(spec.wait_ticks),
            wait_ticks=list(spec.wait_ticks),
            action_count=spec.actions,
            max_waits=spec.max_waits,
            after_drop_only=True,
            preprocessing_sha256=preprocessing_hash(spec),
        )
    if spec.version in (WEB_VERSION, V2):
        contract.update(
            world_x_bounds=list(spec.x_bounds),
            pixels_per_unit=108,
            hold_ticks=spec.hold_ticks,
        )
    return contract


def screen_x(p, world_x):
    if is_web(p):
        return 960 + (world_x - p.width / 2) * 108
    left, _, right, _ = p.rect(p.board)
    return left + world_x / p.width * (right - left)


def compatible(p, spec):
    """Relate the camera's native profile ID to the actor's public coordinates."""
    if spec.version == V2:
        if not spec.wait_ticks and spec.hold_ticks != 16:
            raise ValueError("research timing control is not deployable")
        if spec.feature_set in ("F2", "F3"):
            raise ValueError("motion oracle is not a deployable sensor")
        spec = spec.original()
    if spec.version == WEB_VERSION:
        if (
            not is_web(p)
            or tuple(p.viewport) != (1920, 1080)
            or p.dpr != 1
            or p.rect(p.board) != (625, 40, 1295, 1010)
            or spec.hold_ticks != 16
            or not np.allclose(spec.x_bounds, (0.444, 5.604), rtol=0, atol=1e-6)
        ):
            raise ValueError("wrong Classic calibration")
    elif p.profile_id != "instrument-1-" + p.config_hash:
        raise ValueError("unknown camera")
    if (
        p.schema != SIM_SCHEMA
        or p.profile_id != spec.profile_id
        or (p.hz, p.action_bins, p.types, p.spawnable, p.max_objects)
        != (spec.hz, spec.actions, spec.types, spec.spawnable, spec.cap)
        or not np.allclose(
            [p.width, p.height, p.velocity_reference, *p.radii],
            [spec.width, spec.height, spec.velocity_reference, *spec.radii],
            rtol=1e-6,
            atol=1e-7,
        )
    ):
        raise ValueError("camera, vocabulary or action decoder mismatch")


def load_bundle(path, sha256, device="cpu"):
    with nullcontext(path) if hasattr(path, "read") else Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError("bundle checksum")
        f.seek(0)
        s = torch.load(f, map_location="cpu", weights_only=True)
    spec = spec_from_dict(s["spec"])
    expected = STUDY_FORMAT if spec.version == V2 else FORMAT
    if s["format"] != expected or device not in ("cpu", "mps"):
        raise ValueError("unsupported model")
    p = Profile(**s["camera"])
    compatible(p, spec)
    if s["decoder"] != decoder(spec):
        raise ValueError("unexpected action contract")
    if s["normalization"] != {
        "position": [spec.width, spec.height],
        "velocity": spec.velocity_reference,
        "private_timers": False,
    }:
        raise ValueError("unexpected normalization")
    actor = Actor(spec)
    vision = PerceptionModel(p)
    for key, model in (("model", actor), ("vision", vision)):
        model.load_state_dict(s[key], strict=True)
        if not all(torch.isfinite(a).all().item() for a in model.state_dict().values()):
            raise ValueError("non-finite parameters")
        model.eval()
    cfg = s["inference"]
    if cfg.get("calibrated") is not True or not 0 < cfg["threshold"] < 1:
        raise ValueError("requires calibrated perception")
    if is_web(p) and (cfg.get("panel") != "web" or cfg.get("refine") is not False):
        raise ValueError("mismatched web UI reader")
    predictor = Predictor(vision, p, s["size"], device=device, **cfg)
    return Proposer(predictor, actor.to(device), s["identity"]["actor_sha256"])


def public_input(obs, p):
    """Identical visibility and confidence checks for a crop audit and live policy."""
    if obs["global"]["gameplay_state"] == "game_over":
        return None, None, "terminal"
    if obs["global"]["can_drop"] is False:
        return None, None, "not_ready"
    if not obs["validity"]["policy_ready"]:
        return None, None, obs["validity"].get("reason") or "uncertain_observation"
    state = policy_state([obs], p)
    if not state["policy_ready"][0]:
        return None, None, "missing_public_state"
    batch = pack(state, estimated=True)
    if not batch["action_mask"].any():
        return None, None, "empty_mask"
    conf = obs["validity"]["ui_confidence"]
    scores = [
        float(conf[k])
        for k in ("current_type", "next_type", "can_drop", "gameplay_state", "drop_x")
    ]
    if not all(0.65 <= c <= 1.00001 for c in scores):
        return None, None, "uncertain_ui"
    return batch, min(scores), None


class Proposer:
    """One instance per stream. Timestamps and now must use the same seconds clock."""

    def __init__(self, predictor, actor, policy_id):
        self.predictor = predictor
        self.camera = predictor.geometry.profile
        self.actor = actor.eval()
        self.device = predictor.device
        compatible(self.camera, self.actor.spec)
        self.policy_id = policy_id
        self.timings = {}
        self.observation = None
        self._clock = None
        self._pending = None
        self._waits = 0

    def acknowledge(self, proposal):
        """Only accept this instance's most recent, actually executed proposal."""
        if self._pending is None or self._pending[0] is not proposal:
            raise ValueError("unknown or stale proposal")
        _, session = self._pending
        self._pending = None
        self._clock = (session, proposal.observation_timestamp)
        self._waits = self._waits + 1 if proposal.action_type == "wait" else 0

    @torch.inference_mode()
    def propose(self, views, *, now, crop_map=map):
        t = time.perf_counter()
        self.observation = None
        self.timings = {}
        frame_time = None
        self._pending = None
        p = self.camera
        spec = self.actor.spec

        def reject(reason):
            self.predictor.stream.reset()
            self.timings["total_ms"] = 1000 * (time.perf_counter() - t)
            return ActionProposal(
                p.profile_id, self.policy_id, frame_time, rejection_reason=reason
            )

        if len(views) != 4 or not all(isinstance(v, PublicView) for v in views):
            return reject("four_rgb_frames_required")
        for v in views:
            if issue := view_issue(v, p):
                return reject(issue)
        frame_time = float(views[-1].timestamp)
        if not math.isfinite(now) or not 0 <= now - frame_time <= MAX_AGE_S:
            return reject("stale_or_future")
        if any(v.session != views[-1].session for v in views):
            return reject("session_change")
        if any(
            not 0 < b.timestamp - a.timestamp <= self.predictor.stream.tracker.horizon
            for a, b in zip(views, views[1:])
        ):
            return reject("timestamp_gap")
        # Crop each input once. The temporal network uses all four images in one forward.
        crops = list(
            crop_map(
                lambda view: extract(view.rgb, self.predictor.camera_geometry), views
            )
        )
        for v, roi in zip(views[:-1], crops[:-1]):
            self.predictor.stream.append(v, roi)
        a = time.perf_counter()
        self.timings["roi_ms"] = 1000 * (a - t)
        obs = self.observation = self.predictor._predict(views[-1], crops[-1], None, a)
        self.timings.update(
            {k + "_ms": 1000 * v for k, v in self.predictor.timings.items()}
        )
        b = time.perf_counter()
        batch, confidence, issue = public_input(obs, p)
        if issue:
            if issue == "terminal":
                self._clock = None
                self._waits = 0
            return reject(issue)
        if spec.version == V2:
            if self._clock is not None and self._clock[0] != views[-1].session:
                self._clock = None
                self._waits = 0
            if self._clock is not None and frame_time <= self._clock[1]:
                return reject("nonadvancing_observation")
            try:
                batch = visible(
                    batch, spec, armed=self._clock is not None, successive=self._waits
                )
            except ValueError:
                return reject("invalid_public_state")
        # MPS compiles an actor graph per input shape. A fixed bounded tensor
        # avoids a cold compilation every time the visible object count grows.
        x = tensor_inputs(batch, self.device, trim=self.device != "mps")
        sync(self.device)
        c = time.perf_counter()
        logits = self.actor(x)
        sync(self.device)
        d = time.perf_counter()
        if not torch.isfinite(logits).all().item():
            return reject("nonfinite_policy")
        probs = distribution(logits, x["action_mask"])[0][0]
        action = int(probs.argmax().item())
        probability = float(probs[action].item())
        if not batch["action_mask"][0, action] or not 0 < probability <= 1:
            return reject("illegal_policy_output")
        e = time.perf_counter()
        wait = spec.wait_ticks[action - 512] if action >= 512 else None
        current = obs["global"]["current_type"]
        world = None if wait else spec.x(current, action)
        normalized = None if wait else world / spec.width
        screen = None if wait else screen_x(p, world)
        complete = time.perf_counter()
        self.timings.update(
            state_ms=1000 * (c - b),
            actor_ms=1000 * (d - c),
            legal_ms=1000 * (e - d),
            action_decode_ms=1000 * (complete - e),
            total_ms=1000 * (complete - t),
        )
        if now + complete - t > frame_time + MAX_AGE_S:
            return reject("expired_during_inference")
        output = ActionProposal(
            p.profile_id,
            self.policy_id,
            frame_time,
            action_type="wait" if wait else "drop",
            action_bin=None if wait else action,
            wait_ticks=wait,
            normalized_x=normalized,
            world_x=world,
            screen_x=screen,
            confidence=probability,
            observation_confidence=min(1.0, confidence),
            valid_until=frame_time + MAX_AGE_S,
            policy_ready=True,
        )
        self._pending = (output, views[-1].session)
        return output
