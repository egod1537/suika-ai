"""Window-consistent jitter in the calibrated board ROI."""

import io
import random
from dataclasses import replace

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .regions import Regions


def jitter(frames, labels, profile):
    scale = random.uniform(0.90, 1.0)
    # Shrinking inside the ROI keeps every originally visible center in view.
    dx = random.uniform(0, 1 - scale)
    dy = random.uniform(0, 1 - scale)
    contrast = random.uniform(0.94, 1.07)
    saturation = random.uniform(0.94, 1.06)
    gamma = random.uniform(0.90, 1.10)
    table = [round(255 * (i / 255) ** gamma) for i in range(256)] * 3
    blur = random.uniform(0.1, 0.55) if random.random() < 0.15 else 0
    jpeg = random.randrange(76, 96) if random.random() < 0.15 else None
    packed = isinstance(frames[0], Regions)
    rect = (
        (0, 0, *frames[0].board.shape[1::-1]) if packed else profile.rect(profile.board)
    )
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    affine = (1 / scale, 0, -dx * w / scale, 0, 1 / scale, -dy * h / scale)
    result = []
    for frame in frames:
        im = Image.fromarray(frame.board if packed else frame)
        roi = im.crop(rect)
        roi = roi.transform(
            roi.size,
            Image.Transform.AFFINE,
            affine,
            Image.Resampling.BILINEAR,
            fillcolor=roi.getpixel((0, 0)),
        )
        im.paste(roi, rect[:2])
        im = ImageEnhance.Contrast(im.point(table)).enhance(contrast)
        im = ImageEnhance.Color(im).enhance(saturation)
        if blur:
            im = im.filter(ImageFilter.GaussianBlur(blur))
        if jpeg:
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=jpeg)
            buf.seek(0)
            with Image.open(buf) as compressed:
                im = compressed.convert("RGB")
        result.append(Regions(np.array(im), frame.ui) if packed else np.array(im))
    labels = [
        replace(
            o,
            x=scale * o.x + dx * profile.width,
            y=scale * o.y + (1 - scale - dy) * profile.height,
            radius=scale * o.radius,
            vx=None if o.vx is None else scale * o.vx,
            vy=None if o.vy is None else scale * o.vy,
        )
        for o in labels
    ]
    return result, labels
