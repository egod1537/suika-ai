from collections import deque

from ..models.tracker import Tracker


class Stream:
    def __init__(self, profile):
        self.profile = profile
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=4)
        self.session = None
        self.tracker = Tracker(self.profile)
        self.danger_since = None

    def append(self, view, regions=None):
        if (
            self.session != view.session
            or self.frames
            and not 0 < view.timestamp - self.frames[-1][1] <= self.tracker.horizon
        ):
            self.reset()
        self.session = view.session
        self.frames.append(
            (view.rgb.copy() if regions is None else regions, view.timestamp)
        )
        return zip(*self.frames)
