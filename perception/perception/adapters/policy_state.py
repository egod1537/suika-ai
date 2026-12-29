import numpy as np

from ..contracts import SCHEMA


def policy_state(observations, profile, limit=128):
    batch = len(observations)
    objects = np.zeros((batch, limit, 5 + profile.types), np.float32)
    mask = np.zeros((batch, limit), bool)
    valid = np.zeros_like(objects, dtype=bool)
    confidence = np.zeros_like(mask, dtype=np.float32)
    overflow, ready = [], []
    globals_ = np.zeros((batch, 2 * profile.spawnable + 3), np.float32)
    gv = np.zeros_like(globals_, bool)
    for b, obs in enumerate(observations):
        if obs["profile_id"] != profile.profile_id or obs["schema_version"] != SCHEMA:
            raise ValueError("policy profile/schema mismatch")
        flags = obs["validity"]
        overflow.append(flags["overflow"] or len(obs["objects"]) > limit)
        g = obs["global"]
        for i, key in enumerate(("current_type", "next_type")):
            k = g.get(key)
            if k is not None:
                if k not in range(profile.spawnable):
                    raise ValueError("unknown spawn type")
                start = i * profile.spawnable
                globals_[b, start + k] = 1
                gv[b, start : start + profile.spawnable] = True
        for j, key in enumerate(("drop_x", "can_drop", "cooldown_estimate_ticks"), -3):
            if g.get(key) is not None:
                globals_[b, j] = g[key] / profile.hz if j == -1 else g[key]
                gv[b, j] = True
        ready.append(bool(flags.get("policy_ready")) and not overflow[-1])
        for n, o in enumerate(
            sorted(obs["objects"], key=lambda v: v["track_id"])[:limit]
        ):
            k = o["type_id"]
            if k not in profile.type_ids:
                raise ValueError("unknown object type")
            row, v = objects[b, n], valid[b, n]
            row[:2], v[:2] = o["center_xy"], True
            if o["velocity_xy"] is not None:
                row[2:4], v[2:4] = np.asarray(o["velocity_xy"]) / 10, True
            if o["omega_valid"] and o["omega"] is not None:
                row[4], v[4] = o["omega"] / 10, True
            row[5 + k], v[5:] = 1.0, True
            mask[b, n], confidence[b, n] = True, o["confidence"]
    return dict(
        objects=objects,
        object_mask=mask,
        feature_valid=valid,
        omega_valid=valid[:, :, 4],
        confidence=confidence,
        overflow=np.asarray(overflow),
        policy_ready=np.asarray(ready),
        global_features=globals_,
        global_valid=gv,
    )
