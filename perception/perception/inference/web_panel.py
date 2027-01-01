"""Visual checks for the measured, recentered Classic canvas only."""

import numpy as np

from ..contracts import SIM_SCHEMA, WEB_RENDERER


def is_web(p):
    return p.schema == SIM_SCHEMA and p.profile_id.startswith(WEB_RENDERER + "-")


def guide(state):
    """The white stripe between the preview and the box rim is only visible when ready."""
    if state.shape != (64, 192, 3):
        raise ValueError("unrecognized camera crop")
    stripe = state[33:37, 94:98]
    sides = state[33:37, [85, 86, 105, 106]]
    # Soft resampling at the edges. A white screen is not an aiming line.
    return bool(
        (stripe.min(axis=2) >= 249).sum() >= 12
        and (sides.min(axis=2) < 238).sum() >= 12
    )


def visible_line(rgb):
    """A tall pile can cover the guide above the rim. Look for exposed
    sections in the original resolution, with both edges at the cursor.
    """
    if rgb.shape != (1080, 1920, 3):
        return False
    band = rgb[206:1003, 950:970]
    white = band[:, 7:13].min(axis=(1, 2)) >= 250
    edges = (band[:, [0, 19]].min(axis=2) < 243).all(axis=1)
    visible = white & edges
    return bool(visible[:35].sum() >= 8 or visible.sum() >= 20)


def crop_line(board):
    """Independent check for saved 256 by 371 web crops, after bilinear resizing."""
    if board.shape != (371, 256, 3) or board.dtype != np.uint8:
        return False
    strip = board[64:368, 124:132]
    # The two central pixels map to the centre of the eight-pixel aiming stripe.
    # Require both darker shoulders, several consecutive rows and enough total span.
    center = strip[:, 3:5].min(axis=(1, 2)) >= 250
    edges = (strip[:, [0, 7]].min(axis=2) < 243).all(axis=1)
    hit = center & edges
    return bool(
        hit.sum() >= 8
        and np.any(np.convolve(hit, np.ones(5, dtype=np.int16), mode="valid") == 5)
    )


def empty(board):
    """Test the visible floor, excluding the fixed guide and the edges of the box."""
    height, width = board.shape[:2]
    strip = board[
        round(height * 0.92) : round(height * 0.985),
        round(width * 0.02) : round(width * 0.98),
    ]
    # The light coloured floor has a narrow, measured colour range. Every
    # grounded piece covers at least one of these pixels, including at a wall.
    return bool(
        strip.size
        and strip[..., 0].min() >= 220
        and strip[..., 1].min() >= 200
        and np.median(strip[..., 2]) < 225
        and strip[..., 2].min() >= 145
    )


def check_panel(ui, estimates, confidence, rgb, *, saved_cue=False):
    """Read a cue from the panel. The network still supplies both piece labels."""
    ready = guide(ui[3]) or visible_line(rgb) or (saved_cue and crop_line(rgb))
    estimates["can_drop"] = ready
    estimates["drop_x"] = 0.5 if ready else None
    confidence["drop_x"] = float(ready)
    confidence["can_drop"] = 1.0
    if not ready:
        estimates["current_type"] = None
        confidence["current_type"] = 0.0


def result_screen(rgb):
    """A dimmed surround and the large light book of the existing results dialog."""
    if rgb.shape != (1080, 1920, 3):
        return False
    corners = rgb[10:55:8, 20:90:10]
    return bool(
        50 < corners[..., 0].mean() < 145
        and corners[..., 1].mean() < 115
        and rgb[240:800:16, 520:1400:16, 0].mean() > 150
    )
