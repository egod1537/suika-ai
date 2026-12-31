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
        x = features(crop.ui[2])
        if x is None or len(x) != len(str(value)):
            continue
        records += 1
        for row, key in zip(x, str(value), strict=True):
            digit = int(key)
            grams[digit] += np.outer(row, row)
            sums[:, digit] += row
            count[digit] += 1
    result = {"records": records, "attempted": limit, "digit_count": count.tolist()}
    if count.min() < 2:
        return None, result
    # Equal weight per digit. Export coefficients only, never training crops.
    g = (grams / count[:, None, None]).sum(0)
    w = np.linalg.solve(g + 0.04 * np.eye(DIMS), sums / count)
    return w.astype(np.float32).tolist(), result
