"""Training-only binding for a read-only, paused physics tick."""

from ..contracts import Label, Snapshot


class SimulatorAdapter:
    source = "synthetic"

    def __init__(self, env, profile):
        self.env, self.profile = env, profile
        if not callable(getattr(env, "capture_observation", None)):
            raise RuntimeError(
                "P1 requires atomic capture_observation with RGB and same-tick labels"
            )

    def capture(self):
        before = self.env.state_hash()
        w, h = self.profile.viewport
        raw = self.env.capture_observation(width=w, height=h, include_labels=True)
        if self.env.state_hash() != before:
            raise RuntimeError("renderer advanced physics or RNG")
        snap = Snapshot(**{**raw, "objects": [Label(**o) for o in raw["objects"]]})
        snap.validate(self.profile)
        return snap
