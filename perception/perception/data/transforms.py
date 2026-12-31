from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageEnhance

from .regions import Regions


@dataclass(frozen=True)
class Geometry:
    profile: object
    size: tuple  # network width, height

    @property
    def box(self):
        x, y, r, b = self.profile.rect(self.profile.board)
        w, h = self.size
        scale = min(w / (r - x), h / (b - y))
        rw, rh = max(1, round((r - x) * scale)), max(1, round((b - y) * scale))
        return (w - rw) // 2, (h - rh) // 2, rw, rh

    def project(self, x, y):
        left, top, w, h = self.box
        return left + w * x / self.profile.width, top + h * (
            1 - y / self.profile.height
        )

    def unproject(self, u, v):
        left, top, w, h = self.box
        return (u - left) / w * self.profile.width, (
            1 - (v - top) / h
        ) * self.profile.height

    def board_image(self, image, flip=False):
        return self.fit(image.crop(self.profile.rect(self.profile.board)), flip)

    def fit(self, crop, flip=False):
        left, top, w, h = self.box
        if crop.size != (w, h):
            crop = crop.resize((w, h), Image.Resampling.BILINEAR)
        if flip:
            crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        canvas = Image.new("RGB", self.size)
        canvas.paste(crop, (left, top))
        return np.array(canvas)


def reflect(label, width):
    return replace(
        label,
        x=width - label.x,
        vx=None if label.vx is None else -label.vx,
        angle=None if label.angle is None else np.pi - label.angle,
        omega=None if label.omega is None else -label.omega,
    )


def inputs(frames, times, geometry, flip=False, brightness=1.0):
    import torch

    if (
        not 1 <= len(frames) <= 4
        or len(frames) != len(times)
        or not np.isfinite(times).all()
    ):
        raise ValueError("expected one through four timestamped frames")
    if np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must increase")
    packed = isinstance(frames[-1], Regions)
    images = [Image.fromarray(f.board if packed else f) for f in frames]
    if brightness != 1.0:
        images = [ImageEnhance.Brightness(i).enhance(brightness) for i in images]
    convert = geometry.fit if packed else geometry.board_image
    board = [convert(i, flip) for i in images]
    pad = 4 - len(board)
    board = [np.zeros_like(board[0]) for _ in range(pad)] + board
    ui = []
    for index, roi in enumerate(geometry.profile.ui):
        if packed:
            crop = Image.fromarray(frames[-1].ui[index])
            if brightness != 1.0:
                crop = ImageEnhance.Brightness(crop).enhance(brightness)
        else:
            crop = images[-1].crop(geometry.profile.rect(roi))
        crop = crop.resize((96, 32), Image.Resampling.BILINEAR)
        if flip and index == 0:
            crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ui.append(np.array(crop))

    def tensor(a):
        return torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float().div_(255)

    return dict(
        board=tensor(board),
        ui=tensor(ui),
        dt=torch.tensor([0.0] * pad + [float(t - times[-1]) for t in times]),
        temporal_valid_mask=torch.tensor([False] * pad + [True] * len(images)),
    )
