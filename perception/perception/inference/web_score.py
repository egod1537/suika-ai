"""Digit features for the measured score ROI. These never enter the actor."""

import numpy as np
from scipy.ndimage import find_objects, label

COLS, ROWS = 10, 14
DIMS = COLS * ROWS + 2


def features(crop):
    if crop.shape != (64, 192, 3) or crop.dtype != np.uint8:
        return None
    # Current score is centred above the smaller best score. Subtract the
    # warm background and project the light interiors of the digits.
    rgb = crop[7:58, 30:162]
    r, g, b = rgb.transpose(2, 0, 1)
    mask = (r >= 230) & (g >= 165)
    components, n = label(mask, structure=np.ones((3, 3), np.uint8))
    glyphs = []
    for k, (yslice, xslice) in sorted(
        enumerate(find_objects(components), 1), key=lambda pair: pair[1][1].start
    ):
        width = xslice.stop - xslice.start
        height = yslice.stop - yslice.start
        if not (4 <= width <= 25 and 17 <= height <= 34):
            continue
        if not 16 <= 0.5 * (yslice.stop + yslice.start) <= 38:
            continue
        ink = components[yslice, xslice] == k
        # Pool each digit separately so the surrounding panel and the smaller
        # best score cannot join two neighbouring digits.
        ys = np.round(np.linspace(0, height, ROWS + 1)).astype(int)
        xs = np.round(np.linspace(0, width, COLS + 1)).astype(int)
        sums = np.zeros((height + 1, width + 1), np.float32)
        sums[1:, 1:] = ink.cumsum(0).cumsum(1)
        table = sums[ys[:, None], xs]
        area = np.maximum(np.diff(ys)[:, None] * np.diff(xs), 1)
        means = np.diff(np.diff(table, axis=1), axis=0) / area
        glyphs.append(np.r_[means.ravel(), width / height, 1])
    if not 1 <= len(glyphs) <= 6:
        return None
    return np.asarray(glyphs, np.float32)


class ScoreReader:
    def __init__(self, weights):
        w = np.asarray(weights, np.float32)
        if w.shape != (DIMS, 10) or not np.isfinite(w).all():
            raise ValueError("invalid digit classifier")
        self.weights = w

    def __call__(self, crop):
        x = features(crop)
        if x is None:
            return None, 0.0
        z = x @ self.weights
        digits = z.argmax(1)
        confidence = float(
            np.min(
                1 / np.exp(np.clip((z - z.max(1, keepdims=True)) * 12, -50, 0)).sum(1)
            )
        )
        if confidence < 0.75 or (len(digits) > 1 and digits[0] == 0):
            return None, confidence
        return int("".join(str(d) for d in digits)), confidence
