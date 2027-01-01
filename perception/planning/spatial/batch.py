"""Low-latency implementation for public, axis-aligned decision batches."""

import numpy as np

from .config import FEATURES, NAMES
from .evaluator import DEFAULT, evaluate
from .observation import from_public

try:
    from . import _kernel
except ImportError:
    _kernel = None


def extract(
    batch, profile, danger, cfg=DEFAULT, *, details=False, native=None
):
    """Only preview, kind and visible positions participate. Shapes end in [N,4+K]."""
    x = batch["objects"]
    mask = batch["object_mask"]
    shape = mask.shape[:-1]
    n = mask.shape[-1]
    s = profile.spawnable if hasattr(profile, "spawnable") else profile.S
    g = batch["globals"] if "globals" in batch else batch["global"]
    if (
        x.shape != mask.shape + (4 + len(profile.radii),)
        or n != profile.cap
        or mask.dtype != bool
        or g.shape != shape + (2 * s + 3,)
    ):
        raise ValueError("invalid spatial input shape or capacity")
    if "global_valid" in batch:
        g = np.where(batch["global_valid"], g, 0)
    x = x.reshape(-1, n, x.shape[-1])
    mask = mask.reshape(-1, n)
    g = g.reshape(len(mask), -1) if len(mask) else g.reshape(0, 2 * s + 3)
    if native is True and (_kernel is None or cfg.pair_matching != "greedy"):
        raise RuntimeError(
            "native greedy kernel unavailable. Run python -m scripts.build_spatial"
        )
    if _kernel is not None and native is not False and cfg.pair_matching == "greedy":
        scores, per = _kernel.batch(
            x,
            mask,
            g,
            profile.width,
            profile.height,
            danger,
            profile.radii,
            s,
            cfg.ray_samples,
            cfg.ladder_max_edges,
            cfg.corner_side_w,
            cfg.corner_floor_h,
            cfg.pair_radius_scale,
            cfg.blocker_decay,
            cfg.ladder_min_edge,
            cfg.tolerance,
            cfg.use_row,
            cfg.use_opposite_corner,
            details,
        )
    else:
        scores = np.empty((len(mask), len(NAMES)), np.float32)
        per = np.zeros(mask.shape + (len(FEATURES),), np.float32) if details else None
        for t in range(len(mask)):
            obs = from_public(
                dict(objects=x[t], object_mask=mask[t], globals=g[t]), profile, danger
            )
            result = evaluate(obs, cfg)
            scores[t] = [result.features[k] for k in NAMES]
            if details and result.per_object:
                per[t, mask[t]] = [[o[k] for k in FEATURES] for o in result.per_object]
    return scores.reshape(shape + (len(NAMES),)), per.reshape(
        shape + (n, len(FEATURES))
    ) if details else None


def augment(batch, spec):
    """Feature arm and capacity control use exactly the same encoder widths."""
    if spec.strategy == "spatial_control":
        # Duplicate visible inputs. No new information, same number of trainable weights.
        batch["spatial_objects"] = batch["objects"][..., :9].copy()
        batch["spatial_globals"] = batch["globals"][..., :6].copy()
    elif spec.strategy == "spatial_v0_1":
        scores, objects = extract(batch, spec, spec.danger_line, details=True)
        batch.update(spatial_objects=objects, spatial_globals=scores)
    return batch
