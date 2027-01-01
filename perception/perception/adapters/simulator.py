"""Read a paused decision tick under single-owner access. No simulation advances."""

import math
import os
from threading import get_ident
from time import perf_counter

import numpy as np

from ..contracts import SIM_SCHEMA, Label, Snapshot
from .display import RENDERER, Display


def _check_observation(state, obs, p):
    # C++ emits active objects in increasing entity order, followed by zero padding.
    objects = state["objects"]
    n = len(objects)
    mask, rows = obs["object_mask"], obs["objects"]
    if (
        n > p.max_objects
        or mask.shape != (p.max_objects,)
        or rows.shape != (p.max_objects, 4 + p.types)
        or not np.all(mask[:n] == 1)
        or np.any(mask[n:])
        or np.any(rows[n:])
    ):
        raise ValueError("observation count, shape or padding mismatch")
    last = -1
    expected = np.zeros_like(rows[:n])
    for i, o in enumerate(objects):
        k = o["type"]
        if o["id"] <= last or k not in p.type_ids:
            raise ValueError("object order, ID or type mismatch")
        last = o["id"]
        expected[i, :4] = (
            o["x"] / p.width,
            o["y"] / p.height,
            o["vx"] / p.velocity_reference,
            o["vy"] / p.velocity_reference,
        )
        expected[i, 4 + k] = 1
    if not np.allclose(rows[:n], expected, atol=2e-6, rtol=1e-6):
        raise ValueError("render and policy body mismatch")
    globals_ = obs["global"]
    s = p.spawnable
    encoded = np.zeros(2 * s + 2, np.float32)
    for i, key in enumerate(("current_token", "next_token")):
        k = state[key]
        if k is not None and k in range(s):
            encoded[i * s + k] = 1
    encoded[-2:] = (state["drop_x"] / p.width, state["can_drop"])
    if (
        globals_.shape != (2 * s + 3,)
        or not np.isfinite(globals_).all()
        or not math.isfinite(obs["danger_timer"])
        or obs["action_mask"].shape != (p.action_bins,)
        or not np.all(obs["action_mask"] == state["can_drop"])
        or not np.allclose(globals_[:-1], encoded, atol=2e-6)
    ):
        raise ValueError("render and policy UI mismatch")


def _ui_labels(frame, p):
    def public_type(k):
        return k if k is not None and k in range(p.spawnable) else None

    ui = dict(
        current_type=public_type(frame["current_token"]),
        next_type=public_type(frame["next_token"]),
        drop_x=frame["drop_x"] / p.width,
        can_drop=bool(frame["can_drop"]),
        score=frame["score"],
        gameplay_state="game_over" if frame["termination_reason"] else "playing",
        cooldown_seconds=None,
        danger_ratio=None,
    )
    ui["valid"] = {k: v is not None for k, v in ui.items()}
    return ui


class SimulatorAdapter:
    source = "synthetic"

    def __init__(self, env, profile, *, episode_id=None, seed=None, display=None):
        self.env, self.profile = env, profile
        self.owner = (os.getpid(), get_ident())
        self.episode_id, self.seed = episode_id, seed
        self.timings = {}
        self.native = profile.schema == SIM_SCHEMA
        if self.native:
            if not episode_id or seed is None or env.config_hash != profile.config_hash:
                raise ValueError(
                    "missing episode or incompatible simulator configuration"
                )
            self.display = display or Display(profile)
            if self.display.profile != profile:
                raise ValueError("display profile mismatch")
        elif not callable(getattr(env, "capture_observation", None)):
            raise RuntimeError("legacy profile needs atomic capture_observation")

    def capture(self, frame_index=0):
        if (os.getpid(), get_ident()) != self.owner:
            raise RuntimeError("simulation is owned by another worker")
        start = perf_counter()
        env, p = self.env, self.profile
        before = env.state_hash()
        try:
            if not self.native:
                w, h = p.viewport
                raw = env.capture_observation(width=w, height=h, include_labels=True)
            else:
                frame = env.frame_state()
                tick = frame["total_ticks"]
                _check_observation(frame, env.observe(), p)
                if env.score != frame["score"] or env.can_drop() != frame["can_drop"]:
                    raise ValueError("frame is not current")
                at = perf_counter()
                rgb, visible = self.display.render(frame)
                render_time = perf_counter() - at
                if env.frame_state()["total_ticks"] != tick:
                    raise RuntimeError("renderer advanced tick")
        finally:
            if env.state_hash() != before:
                raise RuntimeError("renderer advanced physics or RNG")
        if self.native:
            labels = [
                Label(
                    o["id"],
                    o["type"],
                    o["x"],
                    o["y"],
                    p.radii[o["type"]],
                    o["vx"],
                    o["vy"],
                    visible_fraction=f,
                    regression_valid=f >= 0.5
                    and 0 <= o["x"] < p.width
                    and 0 < o["y"] <= p.height,
                )
                for o, f in zip(frame["objects"], visible, strict=True)
            ]
            snap = Snapshot(
                rgb=rgb,
                tick=tick,
                label_tick=tick,
                timestamp=tick / p.hz,
                episode_id=self.episode_id,
                seed=self.seed,
                profile_id=p.profile_id,
                config_hash=p.config_hash,
                renderer_version=RENDERER,
                image_to_world=p.image_to_world(),
                objects=labels,
                ui=_ui_labels(frame, p),
                frame_index=frame_index,
                schema_version=p.schema,
                provenance={"turn": frame["turn"], "merge_count": frame["merge_count"]},
            )
        else:
            snap = Snapshot(**{**raw, "objects": [Label(**o) for o in raw["objects"]]})
            render_time = 0.0
        snap.validate(p)
        self.timings = dict(render=render_time, gt=perf_counter() - start - render_time)
        return snap
