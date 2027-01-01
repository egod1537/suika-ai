"""Read-only replay join for motion annotations from authorized Classic training clips."""

import json
import math
from collections import deque

import numpy as np


def motion_labels(previous, current, dt, *, max_speed, max_gap):
    """Only same-identity, contiguous samples can define a derivative."""
    merged = current["merged"]  # Suppress ambiguous poses at the merge boundary.
    visible = current["angle_visible"]
    first = previous is None or not 0 < dt <= max_gap
    changed = not first and (
        previous["entity_id"] != current["entity_id"]
        or previous["type_id"] != current["type_id"]
    )
    jump = (
        not first
        and math.hypot(current["x"] - previous["x"], current["y"] - previous["y"])
        > max_speed * dt
    )
    contiguous = (
        not (first or changed or jump or merged)
        and previous["regression_valid"]
        and current["regression_valid"]
    )
    rotation = contiguous and previous["angle_visible"] and visible
    ax = (current["vx"] - previous["vx"]) / dt if contiguous else None
    ay = (current["vy"] - previous["vy"]) / dt if contiguous else None
    alpha = (current["omega"] - previous["omega"]) / dt if rotation else None
    return dict(
        ax=ax,
        ay=ay,
        alpha=alpha,
        angular_valid=rotation,
        linear_valid=contiguous,
        new_object=first or changed,
        discontinuity=jump,
    )


def replay_frames(ds, ep, settings, *, mixed_actor=None):
    """Reconstruct label poses only. Every row must match the stored tick and body state."""
    from merge_sim import Simulator

    from ..adapters.web import CLASSIC
    from .provider_simulator import capture_policy
    from .provider_web import trajectory

    p = ds.profile
    seed = ep["seed"]
    mixed = mixed_actor is not None
    if (
        ep["policy"] != capture_policy(seed, mixed=mixed)
        or p.config_hash != ep["config_hash"]
        or (mixed and not ds.manifest.get("decision_only"))
    ):
        raise ValueError("unsupported historical stream")
    # Only the score-side reader reconstructs the trajectory. The four
    # frames handed to the estimator remain free of actions and labels.
    if ep["policy"] == "actor":
        plan = trajectory(seed, p, "actor", 360, mixed_actor)
    else:
        divisor = 9 if mixed else 3
        plan = trajectory(seed, p, ep["policy"], (42, 86, 154)[(seed // divisor) % 3])
    sim = Simulator(CLASSIC, debug_events=True)
    sim.reset(seed)
    metadata = json.loads(ds.checked(ep["labels"]).read_bytes())
    if [x["tick"] for x in metadata] != ep["ticks"]:
        raise ValueError("label index mismatch")
    history = deque(maxlen=settings["stride"])
    slot = now = 0

    def label(tick):
        nonlocal slot
        if slot >= len(metadata) or tick != metadata[slot]["tick"]:
            return
        meta = metadata[slot]
        meta["episode_id"] = ep["episode_id"]
        meta["seed"] = seed
        if meta["frame_index"] != slot:
            raise ValueError("frame index mismatch")
        frame = sim.frame_state()
        if (
            frame["total_ticks"] != tick
            or tick != meta["label_tick"]
            or not math.isclose(meta["timestamp"], tick / p.hz, abs_tol=1.0e-9)
        ):
            raise ValueError("capture clock mismatch")
        actual = frame["objects"]
        text = sim.training_motion()
        if len(actual) != len(meta["objects"]) or len(text) != len(actual):
            raise ValueError("replay count mismatch")
        collisions = {
            i
            for c in frame["contacts"]
            if tick - settings["stride"] < c["tick"] <= tick
            for i in (c["first"], c["second"])
        }
        flash = {v["result"] for v in frame["eliminating"]}
        meta["double_event"] = any(
            a["result_id"] is None and abs(tick - a["tick"]) <= settings["stride"]
            for a in sim.last_result()[-1]["merge_events"]
        )
        old = history[-1] if history else None
        dt = meta["timestamp"] - old["timestamp"] if old else 0.0
        prev = {o["entity_id"]: o for o in old["objects"]} if old else {}
        meta["removed_ids"] = (
            sorted(prev.keys() - {o["entity_id"] for o in meta["objects"]})
            if 0 < dt <= settings["stride"] / p.hz + 1.0e-7
            else []
        )
        for o, f, (i, theta, omega, born) in zip(
            meta["objects"], actual, text, strict=True
        ):
            if not (
                o["entity_id"] == f["id"] == i
                and o["type_id"] == f["type"]
                and theta == f["angle"]
                and all(o[k] == f[k] for k in ("x", "y", "vx", "vy"))
            ):
                raise ValueError("stored RGB/GT pose mismatch")
            if not np.isfinite([theta, omega]).all():
                raise ValueError("invalid pose label")
            merged = i in flash or (
                born == tick and meta["provenance"].get("post_merge")
            )
            o.update(
                angle=math.atan2(math.sin(theta), math.cos(theta)),
                omega=omega,
                birth_tick=born,
                collision=i in collisions,
                merged=merged,
                has_contacted=f["landed"],
                angle_visible=bool(
                    o["regression_valid"]
                    and not merged
                    and o["visible_fraction"] >= settings["min_visibility"]
                    and o["type_id"] not in settings["symmetric_types"]
                ),
            )
            o.update(
                motion_labels(
                    prev.get(i),
                    o,
                    dt,
                    max_speed=settings["max_speed"],
                    max_gap=settings["stride"] / p.hz + 1.0e-7,
                )
            )
        history.append(meta)
        slot += 1

    label(0)
    for a, stop in zip(plan.actions, plan.boundaries, strict=True):
        sim.begin_desktop_decision_at_position(a, sim.action_position(a))
        while now < stop:
            sim.tick()
            now += 1
            if slot < len(metadata) and now == metadata[slot]["tick"]:
                label(now)
    if slot != len(metadata) or sim.state_hash() != plan.final_hash:
        raise ValueError("incomplete replay")
    return metadata
