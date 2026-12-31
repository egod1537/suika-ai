"""A bounded, train-split-only classifier for the score panel."""

import numpy as np

from perception.data.dataset import WindowDataset
from perception.inference.web_score import DIMS, features


def fit(c, base):
    data = WindowDataset(c.input("dataset").parent, "train", base["size"])
    grams = np.zeros((10, DIMS, DIMS), np.float64)
    sums = np.zeros((DIMS, 10), np.float64)
    count = np.zeros(10, int)
    records = 0
    probe = []
    limit = min(2500, len(data))
    for i in range(limit):
        if i % 48 == 0:
            if c.stopping():
                c.checkpoint("digit_fit", dict(next=0))
                raise InterruptedError
            c.progress("digit_fit", i, limit, "windows")
        crop, meta = data.raw(i)[-1]
        value = meta["ui"].get("score")
        if type(value) is not int or value < 0:
            continue
        pixels = crop.ui[2]
        x = features(pixels)
        if len(probe) < 10 and (not probe or probe[-1]["target"] != value):
            from scipy.ndimage import find_objects, label

            boxes = find_objects(
                label((pixels[..., 0] >= 230) & (pixels[..., 1] >= 165))[0]
            )
            probe.append(
                dict(
                    target=value,
                    shape=list(pixels.shape),
                    detected=len(x) if x is not None else 0,
                    components=[
                        [y.start, y.stop, a.start, a.stop]
                        for y, a in boxes
                        if y.stop - y.start >= 6
                    ][:10],
                    peak=pixels[16:44, 54:138].max(axis=(0, 1)).tolist(),
                )
            )
        if x is None or len(x) != len(str(value)):
            continue
        records += 1
        for row, key in zip(x, str(value), strict=True):
            digit = int(key)
            grams[digit] += np.outer(row, row)
            sums[:, digit] += row
            count[digit] += 1
    result = {
        "records": records,
        "attempted": limit,
        "digit_count": count.tolist(),
        "segments": probe,
    }
    if count.min() < 2:
        return None, result
    # Equal weight per digit. Export coefficients only, never training crops.
    g = (grams / count[:, None, None]).sum(0)
    w = np.linalg.solve(g + 0.04 * np.eye(DIMS), sums / count)
    return w.astype(np.float32).tolist(), result
