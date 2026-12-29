from dataclasses import replace

import numpy as np
import pytest

from perception.adapters.external_observation import PublicView
from perception.adapters.policy_state import policy_state
from perception.adapters.simulator import SimulatorAdapter
from perception.adapters.synthetic_mock import SyntheticMockProvider
from perception.inference.predictor import Predictor
from perception.models.model import PerceptionModel
from perception.models.tracker import Tracker


def test_idempotent_capture_and_clock(profile):
    provider = SyntheticMockProvider(profile)
    a, b = (provider.frame(4, 12) for _ in range(2))
    a.validate(profile)
    assert a.metadata() == b.metadata() and np.array_equal(a.rgb, b.rgb)
    with pytest.raises(ValueError, match="clock"):
        replace(a, label_tick=16).validate(profile)

    class Env:
        calls = 0

        def state_hash(self):
            return self.calls

        def capture_observation(self, **kwargs):
            return a.metadata() | {"rgb": a.rgb}

    env = Env()
    adapter = SimulatorAdapter(env, profile)
    assert adapter.capture().tick == 12
    env.capture_observation = lambda **kwargs: setattr(env, "calls", 2)
    with pytest.raises(RuntimeError, match="advanced"):
        adapter.capture()
    with pytest.raises(RuntimeError, match="atomic"):
        SimulatorAdapter(object(), profile)


def obj(x, k=1):
    return dict(
        type_id=k,
        center_xy=[x, 0.5],
        radius_normalized=0.06,
        velocity_xy=None,
        omega=None,
        omega_valid=False,
        confidence=0.9,
    )


def test_tracking_types_occlusion_time_and_padding(profile):
    tr = Tracker(profile)
    a, b = tr.update([obj(0.3), obj(0.5)], 1.0)
    tr.update([], 1.02)
    c, d = tr.update([obj(0.51), obj(0.31)], 1.05)
    assert (c["track_id"], d["track_id"]) == (b["track_id"], a["track_id"])
    np.testing.assert_allclose(c["velocity_xy"], [0.01 * 7.2 / 0.05, 0])
    merged = tr.update([obj(0.41, 2)], 1.08)[0]
    assert (
        merged["track_id"] not in (a["track_id"], b["track_id"])
        and merged["velocity_xy"] is None
    )
    obs = {
        "schema_version": "1",
        "profile_id": profile.profile_id,
        "objects": [c, merged],
        "global": {"next_type": 2},
        "validity": {"overflow": False, "policy_ready": True},
    }
    arr = policy_state([obs], profile)
    assert arr["objects"].shape == (1, 128, 13) and arr["object_mask"].sum() == 2
    assert arr["objects"][0, 0, 2] == pytest.approx(0.144)
    assert not arr["omega_valid"].any() and not arr["feature_valid"][0, 1, 2]
    limited = policy_state([obs], profile, limit=1)
    assert limited["overflow"].all() and not limited["policy_ready"].any()


def test_stream_fail_closed_and_reset(profile):
    pred = Predictor(PerceptionModel(profile), profile, (72, 100))
    rgb = SyntheticMockProvider(profile).frame(3, 0).rgb
    v = PublicView(rgb, 1.0, "A", profile.profile_id, last_drop_time=0.95)
    assert pred(v)["global"]["cooldown_estimate_ticks"] == 30
    state = pred(replace(v, timestamp=1.08))
    assert state["validity"]["temporal_valid_mask"] == [False, False, True, True]
    for bad in (
        replace(v, overlay=True),
        replace(v, rgb=rgb[:10]),
        replace(v, profile_id="external"),
    ):
        obs = pred(bad)
        assert not obs["validity"]["policy_ready"] and obs["global"]["score"] is None
    assert pred(replace(v, session="B"))["validity"]["temporal_valid_mask"] == [
        False
    ] * 3 + [True]
