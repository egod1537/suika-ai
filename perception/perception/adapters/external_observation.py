"""Only public pixels and caller-observed viewport status enter this adapter."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PublicView:
    rgb: np.ndarray
    timestamp: float
    session: str
    profile_id: str
    overlay: bool = False
    loading: bool = False
    last_drop_time: float | None = None  # last publicly confirmed drop
    danger_indicator: bool | None = (
        None  # visible continuous danger signal, if calibrated
    )
    dpr: float = 1.0
    pixel_format: str = "RGB"


def view_issue(view, profile):
    if view.profile_id != profile.profile_id:
        return "profile_mismatch"
    w, h = profile.viewport
    if view.dpr != profile.dpr:
        return "dpr_mismatch"
    if view.pixel_format != "RGB" or not isinstance(view.rgb, np.ndarray):
        return "format_mismatch"
    if (
        view.rgb.dtype != np.uint8
        or view.rgb.shape != (h, w, 3)
        or not view.rgb.flags.c_contiguous
    ):
        return "viewport_mismatch"
    if view.loading or view.overlay:
        return "loading_or_overlay"
    if (
        not isinstance(view.timestamp, (int, float, np.number))
        or not np.isfinite(view.timestamp)
        or view.timestamp < 0
        or not view.session
    ):
        return "invalid_clock_or_session"
    # Reducing a strided 3-vector by axis triggers an expensive generic loop.
    if all(np.ptp(view.rgb[::8, ::8, channel]) < 3 for channel in range(3)):
        return "blank_frame"
    return None
