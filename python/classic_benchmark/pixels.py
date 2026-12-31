"""Native-size RGB measurements shared by the Classic tools."""

import numpy as np
from PIL import Image


def rgb_pair(reference: Image.Image, actual: Image.Image):
    if reference.size != actual.size:
        raise ValueError(f"Resolution mismatch: {reference.size} vs {actual.size}")
    return tuple(np.asarray(frame.convert("RGB")) for frame in (reference, actual))


def playfield(mask):
    height, width = mask.shape
    return mask[:round(1036 * height / 1080),
                round(590 * width / 1920):round(1330 * width / 1920)]


def compare(reference: Image.Image, actual: Image.Image, *, include_playfield: bool = False) -> dict:
    a, b = rgb_pair(reference, actual)
    if any(np.all(frame == frame[0, 0]) for frame in (a, b)):
        raise ValueError("Refusing to compare a blank frame")
    error = np.abs(a.astype(np.int16) - b)
    worst = error.max(axis=2)
    exact = int(np.count_nonzero(worst == 0))
    result = {
        "resolution": list(reference.size),
        "pixels": worst.size,
        "exact_pixels": exact,
        "exact_percent": 100 * exact / worst.size,
        "within_3_percent": 100 * np.count_nonzero(worst <= 3) / worst.size,
        "within_10_percent": 100 * np.count_nonzero(worst <= 10) / worst.size,
        "mae": float(error.mean()),
        "passes_99_exact": 100 * exact >= 99 * worst.size,
    }
    if include_playfield:
        result["playfield_exact_percent"] = 100 * float((playfield(worst) == 0).mean())
    return result


def difference_mask(reference: Image.Image, actual: Image.Image):
    a, b = rgb_pair(reference, actual)
    return np.any(a != b, axis=2)
