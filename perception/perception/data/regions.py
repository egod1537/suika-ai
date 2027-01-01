"""Public RGB crops. No labels, session, physics or split fields."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

UI_SIZE = (192, 64)


@dataclass(frozen=True)
class Regions:
    board: np.ndarray
    ui: np.ndarray


def extract(rgb, geometry):
    """Only board and four UI rectangles survive. Save no padding."""
    p = geometry.profile

    def roi(rect, size):
        l, t, r, b = p.rect(rect)
        crop = Image.fromarray(np.ascontiguousarray(rgb[t:b, l:r]))
        return np.asarray(crop.resize(size, Image.Resampling.BILINEAR))

    return Regions(
        roi(p.board, geometry.box[2:]), np.stack([roi(rect, UI_SIZE) for rect in p.ui])
    )


def pixels(geometry):
    w, h = geometry.box[2:]
    return w * h + 4 * UI_SIZE[0] * UI_SIZE[1]


def pack(dest, frame):
    flat = frame.board.reshape(-1, 3)
    dest[: len(flat)] = flat
    dest[len(flat) :] = frame.ui.reshape(-1, 3)


def unpack(src, geometry):
    w, h = geometry.box[2:]
    uw, uh = UI_SIZE
    return Regions(src[: w * h].reshape(h, w, 3), src[w * h :].reshape(4, uh, uw, 3))
