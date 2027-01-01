"""Public GameState v2. NumPy only. No IDs, events, simulator, reward or RNG."""

import hashlib
import json

import numpy as np

SCHEMA_V2 = "classic-visible-v2"
MOTION = ("sin_theta", "cos_theta", "omega", "ax", "ay", "alpha")
UNITS = dict(omega="rad/s", ax="board units/s²", ay="board units/s²", alpha="rad/s²")
SCALES = (1.0, 1.0, 20.0, 50.0, 50.0, 100.0)
FIELDS = (
    "objects",
    "object_mask",
    "feature_valid",
    "confidence",
    "globals",
    "global_valid",
    "danger",
    "danger_valid",
    "action_mask",
)


def preprocessing_hash(spec):
    desc = dict(
        schema=SCHEMA_V2,
        layout=FIELDS,
        optional=MOTION,
        scales=SCALES,
        features=spec.feature_set,
        geometry=[spec.width, spec.height, spec.velocity_reference, *spec.radii],
        hz=spec.hz,
        dimensions=[spec.cap, spec.actions, spec.types, spec.spawnable],
        private_mask=["danger", "cooldown", "cursor"],
        x=spec.x_bounds,
        wait=spec.wait_ticks,
        strategy=spec.strategy,
        contact_gap=spec.contact_gap,
    )
    if spec.hold_ticks == 50:
        desc["research_hold_ticks"] = 50
    if getattr(spec, "head", None) in ("flanks", "profile"):
        desc["surface_context"] = spec.head + "-v1"
    return hashlib.sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest()


def expand_mask(drop_mask, wait_ticks, ready, successive, limit):
    mask = np.asarray(drop_mask, bool)
    if not wait_ticks:
        return mask
    can = mask.any(-1) & np.asarray(ready, bool) & (np.asarray(successive) < limit)
    return np.concatenate(
        [mask, np.broadcast_to(can[..., None], mask.shape[:-1] + (len(wait_ticks),))],
        axis=-1,
    )


def visible(
    batch, spec, *, armed=False, successive=0, motion=None, allow_empty_mask=False
):
    """Batched, calibrated normalized XY, velocity / reference and class one-hot.

    The same conversion runs after perception and after public-state packing.
    No state handles or unrestricted keys propagate through this function.
    """
    b = {k: np.asarray(batch[k]) for k in FIELDS}
    mask = b["object_mask"]
    if mask.ndim != 2 or mask.shape[1] != spec.cap or mask.dtype != bool:
        raise ValueError("public state capacity")
    n = len(mask)
    shape = mask.shape + (4 + spec.types,)
    if (
        b["objects"].shape != shape
        or b["feature_valid"].shape != shape
        or b["feature_valid"].dtype != bool
    ):
        raise ValueError("object shape")
    if (
        b["confidence"].shape != mask.shape
        or b["globals"].shape != (n, 2 * spec.spawnable + 3)
        or b["global_valid"].shape != b["globals"].shape
        or b["global_valid"].dtype != bool
    ):
        raise ValueError("public metadata shape")
    if b["action_mask"].shape != (n, 512) or b["action_mask"].dtype != bool:
        raise ValueError("public drop mask")
    valid = b["feature_valid"] & mask[..., None]
    if spec.feature_set == "F0":
        valid[..., 2:4] = False
    x = np.where(valid, b["objects"], 0.0).astype(np.float32)
    ids = x[..., 4:]
    if (
        not np.isfinite(x).all()
        or not np.all(valid[..., :2].all(-1) | ~mask)
        or not ((ids == 0) | (ids == 1)).all()
        or not (ids.sum(-1) == mask).all()
    ):
        raise ValueError("invalid visible object")
    conf = np.where(mask, b["confidence"], 0.0).astype(np.float32)
    if not np.isfinite(conf).all() or not ((conf >= 0) & (conf <= 1)).all():
        raise ValueError("object confidence")
    b.update(objects=x, feature_valid=valid, confidence=conf)
    gv = b["global_valid"].copy()
    gv[:, [-1, -3]] = False
    g = np.where(gv, b["globals"], 0.0).astype(np.float32)
    if not np.isfinite(g).all():
        raise ValueError("visible context")
    if not allow_empty_mask:
        types = g[:, : 2 * spec.spawnable].reshape(n, 2, spec.spawnable)
        if (
            not (types.sum(-1) == 1).all()
            or not ((types == 0) | (types == 1)).all()
            or not (g[:, -2] == 1).all()
        ):
            raise ValueError("not a visible decision")
    legal = expand_mask(
        b["action_mask"] & (g[:, -2:-1] == 1),
        spec.wait_ticks,
        armed,
        successive,
        spec.max_waits,
    )
    if not allow_empty_mask and not legal.any(-1).all():
        raise ValueError("no visible action")
    b.update(
        globals=g,
        global_valid=gv,
        danger=np.zeros(n, np.float32),
        danger_valid=np.zeros(n, bool),
        action_mask=legal,
    )
    if spec.feature_set in ("F2", "F3"):
        values = np.zeros(mask.shape + (len(MOTION),), np.float32)
        ok = np.zeros_like(values, bool)
        if motion is not None:
            data, known = motion
            if (
                data.shape != values.shape
                or known.shape != ok.shape
                or known.dtype != bool
            ):
                raise ValueError("motion shape")
            ok = known & mask[..., None]
            if spec.feature_set == "F2":
                ok[..., 3:] = False
            ok[..., :2] = ok[..., :2].all(-1, keepdims=True)
            values = np.where(ok, data, 0.0).astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError("invalid motion")
            values /= np.asarray(SCALES, np.float32)
        b.update(motion=values, motion_valid=ok)
    if spec.strategy in ("spatial_v0_1", "spatial_control"):
        from .spatial.batch import augment

        augment(b, spec)
    return b
