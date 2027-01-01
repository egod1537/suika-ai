"""Pixel-only template baseline for the calibrated instrument display."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from ..adapters.display import PALETTE, PANEL, STATUS, score_text

PANEL_SIZES = ((128, 64), (64, 64), (128, 32), (128, 64))


def _nearest(color, palette):
    # Ignore contrast shifts, reject weak chromatic evidence.
    palette = np.asarray(palette, dtype=np.float32)
    norm = np.linalg.norm(color)
    if norm < 90:
        return None, 0.0
    direction = color / norm
    distance = np.linalg.norm(
        direction - palette / np.linalg.norm(palette, axis=1, keepdims=True), axis=1
    )
    idx = int(np.argmin(distance))
    return (idx if distance[idx] < 0.16 else None), max(0.0, 1 - float(distance[idx]))


def _glyphs(rgb):
    gray = rgb.astype(np.float32).mean(-1)
    gray = np.maximum(0.0, gray - np.median(gray))
    # Six fixed-width positions with the same baselines as the public score.
    return np.stack(
        [
            gray[:, round(i * gray.shape[1] / 6) : round((i + 1) * gray.shape[1] / 6)][
                :, : gray.shape[1] // 6
            ].reshape(-1)
            for i in range(6)
        ]
    )


@lru_cache(maxsize=12)
def _digits(w, h):
    bank = []
    for k in range(10):
        image = Image.new("RGB", (384, 96), PANEL)
        score_text(ImageDraw.Draw(image), (0, 0, 384, 96), k * 111111)
        array = np.asarray(
            image.resize((192, 64), Image.Resampling.BILINEAR).resize(
                (w, h), Image.Resampling.BILINEAR
            )
        )
        bank.append(_glyphs(array)[-1])
    bank = np.stack(bank)
    return bank / np.maximum(1.0, np.linalg.norm(bank, axis=1, keepdims=True))


def ocr(rgb):
    glyphs = _glyphs(rgb)
    bank = _digits(rgb.shape[1], rgb.shape[0])
    active = glyphs.max(axis=1) > 65
    if not active[-1] or np.any(active[:-1] & ~active[1:]):
        return None, 0.0
    glyphs = glyphs[active]
    sims = (
        glyphs @ bank.T / np.maximum(1.0, np.linalg.norm(glyphs, axis=1, keepdims=True))
    )
    score = float(np.clip(sims.max(axis=1).min(), 0.0, 1.0))
    if score < 0.85:
        return None, score
    return int("".join(map(str, sims.argmax(axis=1)))), score


def _patch(image, x, y):
    h, w = image.shape[:2]
    x, y = round(x * w), round(y * h)
    return np.median(image[y - 1 : y + 2, x - 1 : x + 2], axis=(0, 1))


def recognize(crops, profile, sizes=None):
    if sizes:
        crops = [
            np.asarray(Image.fromarray(x).resize(size, Image.Resampling.BILINEAR))
            for x, size in zip(crops, sizes, strict=True)
        ]
    current, next_token, score, state = crops
    token_colors = PALETTE[: profile.spawnable]
    first, a = _nearest(_patch(current, 0.5, 80 / 192), token_colors)
    second, b = _nearest(_patch(next_token, 0.5, 0.5), token_colors)
    status, d = _nearest(_patch(state, 51 / 384, 0.5), list(STATUS.values()))
    points, c = ocr(score)
    can = None if status is None else status == 0
    phase = None if status is None else ("game_over" if status == 2 else "playing")
    bar = (
        current[round(current.shape[0] * 0.815) : round(current.shape[0] * 0.92), :, 0]
        .astype(float)
        .mean(axis=0)
    )
    cut = np.median(bar) + 0.70 * (bar.max() - np.median(bar))
    marker = np.flatnonzero(bar > cut)
    pos = None
    if 0 < len(marker) < current.shape[1] * 0.08 and bar.max() - np.median(bar) > 80:
        pos = float(
            np.clip(
                ((marker.mean() + 0.5) * 384 / current.shape[1] - 0.5 - 12) / 360, 0, 1
            )
        )
    return dict(
        current_type=first,
        next_type=second,
        score=points,
        gameplay_state=phase,
        can_drop=can,
        drop_x=pos,
    ), dict(
        current_type=a,
        next_type=b,
        score=c,
        gameplay_state=d,
        can_drop=d,
        drop_x=float(pos is not None),
    )
