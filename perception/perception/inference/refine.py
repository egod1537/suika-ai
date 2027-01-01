"""Optional sub-pixel circle fit around CNN proposals for the instrument profile.

No type, radius table, object labels or physics APIs are consulted. Reject fits
without sufficient angular support and retain the original network prediction.
"""

import numpy as np

ANGLES = np.arange(40) * 2 * np.pi / 40
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES))).astype(np.float32)
SAMPLES = np.linspace(0.0, 1.0, 68, dtype=np.float32)


def fit_circles(objects, board, stroke):
    if not objects:
        return
    h, w = board.shape[:2]
    centers = np.array(
        [[o["center_xy"][0] * w, (1 - o["center_xy"][1]) * h] for o in objects],
        np.float32,
    )
    radii = np.array([o["radius_normalized"] * w for o in objects], np.float32)
    extent = np.clip(radii * 1.85 + 3, 5, w * 0.55)
    rays = centers[:, None, None, :] + (
        extent[:, None, None, None]
        * SAMPLES[None, None, :, None]
        * DIRECTIONS[None, :, None, :]
    )
    indices = np.floor(rays).astype(np.int32)
    xx, yy = indices[..., 0], indices[..., 1]
    valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    colors = board[yy.clip(0, h - 1), xx.clip(0, w - 1)].astype(np.float32)
    start = colors[:, :, :1, :]
    diff = np.square(colors - start).sum(-1)
    threshold = np.maximum(35.0, 0.30 * start.max(-1))
    outside = (diff >= np.square(threshold)) | ~valid
    k = outside.argmax(-1)
    i = np.arange(len(objects))[:, None]
    a = np.arange(len(ANGLES))[None, :]
    good = (k >= 4) & valid[i, a, k]
    distances = (k - 0.5) * (extent[:, None] / (len(SAMPLES) - 1))
    pts = DIRECTIONS[None, ...] * distances[..., None]
    squared = np.square(distances)
    matrix = np.concatenate([2 * pts, np.ones_like(squared[..., None])], axis=-1)
    for iteration in range(2):
        # The small diagonal also makes empty/degenerate subsets safe to solve.
        left = np.swapaxes(matrix * good[..., None], 1, 2)
        solution = np.linalg.solve(
            left @ matrix + np.eye(3) * 1.0e-6, left @ squared[..., None]
        )[..., 0]
        delta = solution[:, :2]
        radius = np.sqrt(np.maximum(0.0, solution[:, 2] + np.square(delta).sum(-1)))
        residual = np.abs(
            np.linalg.norm(pts - delta[:, None, :], axis=-1) - radius[:, None]
        )
        if iteration == 0:
            good &= residual <= np.maximum(1.5, 0.10 * radius[:, None])
    support = good.sum(-1)
    error = (residual * good).sum(-1) / np.maximum(1, support)
    center = centers + delta
    measured = radius + stroke
    accepted = (
        (support >= len(ANGLES) * 0.60)
        & (error <= np.maximum(0.95, 0.03 * measured))
        & (np.linalg.norm(delta, axis=-1) <= np.maximum(2, 0.55 * measured))
        & (measured > radii * 0.5)
        & (measured < radii * 1.7)
        & (center[:, 0] >= 0)
        & (center[:, 0] < w)
        & (center[:, 1] >= 0)
        & (center[:, 1] < h)
    )
    for j, obj in enumerate(objects):
        obj["cnn_center_xy"] = obj["center_xy"]
        obj["cnn_radius_normalized"] = obj["radius_normalized"]
        obj["circle_refined"] = bool(accepted[j])
        if accepted[j]:
            obj["center_xy"] = [float(center[j, 0] / w), float(1 - center[j, 1] / h)]
            obj["radius_normalized"] = float(measured[j] / w)
