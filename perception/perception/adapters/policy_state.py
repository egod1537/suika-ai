"""Pack screen predictions without inventing unobservable simulator features."""

import numpy as np

from ..contracts import SIM_SCHEMA


def policy_state(observations, profile, limit=None):
    native = profile.schema == SIM_SCHEMA
    start = 4 if native else 5
    limit = profile.max_objects if limit is None else limit
    if not 1 <= limit <= profile.max_objects:
        raise ValueError("invalid policy capacity")
    batch = len(observations)
    objects = np.zeros((batch, limit, start + profile.types), np.float32)
    mask = np.zeros((batch, limit), bool)
    valid = np.zeros_like(objects, dtype=bool)
    confidence = np.zeros_like(mask, dtype=np.float32)
    overflow, ready = [], []
    globals_ = np.zeros((batch, 2 * profile.spawnable + 3), np.float32)
    gv = np.zeros_like(globals_, bool)
    action = np.zeros((batch, profile.action_bins), bool)
    action_valid = np.zeros_like(action)
    danger = np.zeros(batch, np.float32)
    dv = np.zeros(batch, bool)
    extra = {
        k: np.zeros_like(confidence)
        for k in ("omega", "radius_normalized", "visibility")
    }
    extra_valid = {k: np.zeros_like(mask) for k in extra}
    for b, obs in enumerate(observations):
        if (
            obs["profile_id"] != profile.profile_id
            or obs["schema_version"] != profile.schema
        ):
            raise ValueError("policy profile/schema mismatch")
        flags = obs["validity"]
        overflow.append(flags["overflow"] or len(obs["objects"]) > limit)
        g = obs["global"]
        for i, key in enumerate(("current_type", "next_type")):
            k = g.get(key)
            if k is not None and k in range(profile.spawnable):
                j = i * profile.spawnable
                globals_[b, j + k] = 1
                gv[b, j : j + profile.spawnable] = True
        cooldown = g.get("cooldown_seconds")
        if cooldown is None and g.get("cooldown_estimate_ticks") is not None:
            cooldown = g["cooldown_estimate_ticks"] / profile.hz
        for j, value in enumerate((g.get("drop_x"), g.get("can_drop"), cooldown), -3):
            if value is not None:
                globals_[b, j] = value
                gv[b, j] = True
        if gv[b, -2]:
            # GetLegalActions() broadcasts CanDrop() to all bins in this schema.
            action[b] = bool(g["can_drop"])
            action_valid[b] = True
        if g.get("danger_ratio") is not None:
            danger[b], dv[b] = g["danger_ratio"], True
        ids = set()
        for n, o in enumerate(
            sorted(obs["objects"], key=lambda v: v["track_id"])[:limit]
        ):
            k = o["type_id"]
            if k not in profile.type_ids or o["track_id"] in ids:
                raise ValueError("unknown object type or duplicate track")
            ids.add(o["track_id"])
            row, v = objects[b, n], valid[b, n]
            row[:2], v[:2] = o["center_xy"], True
            if o["velocity_xy"] is not None:
                row[2:4], v[2:4] = (
                    np.asarray(o["velocity_xy"]) / profile.velocity_reference,
                    True,
                )
            for key in extra:
                if o.get(key) is not None and (key != "omega" or o.get("omega_valid")):
                    extra[key][b, n], extra_valid[key][b, n] = o[key], True
            if not native and extra_valid["omega"][b, n]:
                row[4], v[4] = o["omega"] / 10, True
            row[start + k], v[start:] = 1.0, True
            mask[b, n], confidence[b, n] = True, o["confidence"]
        can_act = not native or (
            gv[b, :-1].all()
            and action[b].any()
            and g.get("gameplay_state") == "playing"
        )
        ready.append(bool(flags.get("policy_ready")) and not overflow[-1] and can_act)
    if not all(
        np.isfinite(a).all()
        for a in (objects, globals_, confidence, danger, *extra.values())
    ):
        raise ValueError("nonfinite policy feature")
    return dict(
        objects=objects,
        object_mask=mask,
        feature_valid=valid,
        confidence=confidence,
        overflow=np.asarray(overflow),
        policy_ready=np.asarray(ready, dtype=bool),
        global_features=globals_,
        global_valid=gv,
        action_mask=action,
        action_valid=action_valid,
        danger_timer=danger,
        danger_valid=dv,
        **extra,
        **{k + "_valid": v for k, v in extra_valid.items()},
    )
