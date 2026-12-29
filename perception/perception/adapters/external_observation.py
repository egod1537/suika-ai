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


def view_issue(view, profile):
    if view.profile_id != profile.profile_id:
        return "profile_mismatch"
    w, h = profile.viewport
    if view.rgb.dtype != np.uint8 or view.rgb.shape != (h, w, 3):
        return "viewport_mismatch"
    if view.loading or view.overlay:
        return "loading_or_overlay"
    if not np.isfinite(view.timestamp) or not view.session:
        return "invalid_clock_or_session"
    if np.ptp(view.rgb[::8, ::8]) < 3:
        return "blank_frame"
    return None
