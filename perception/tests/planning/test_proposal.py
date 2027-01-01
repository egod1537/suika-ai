"""Exercise the deployment boundary with public pixels and an isolated fake network."""

from types import SimpleNamespace

import numpy as np
import pytest

from perception.adapters.external_observation import PublicView
from perception.contracts import Profile
from perception.data.transforms import Geometry
from perception.inference.stream import Stream
from planning import proposal
from planning.policy import Actor, PolicySpec


def setup():
    p = Profile(
        profile_id="instrument-1-test",
        config_hash="test",
        width=7.0,
        height=10.0,
        types=2,
        spawnable=2,
        radii=(0.2, 0.5),
        type_ids=(0, 1),
        max_objects=5,
        policy_version="merge-4",
        action_bins=8,
        velocity_reference=10.0,
        hz=120,
    )
    spec = PolicySpec(
        p.profile_id, "fixture", 8, 2, 2, 5, 7.0, 10.0, 10.0, p.radii, 0.01, 120
    )
    g = Geometry(p, (96, 128))
    obs = {
        "global": {
            "current_type": 1,
            "next_type": 0,
            "gameplay_state": "playing",
            "can_drop": True,
            "drop_x": 0.5,
        },
        "profile_id": p.profile_id,
        "schema_version": p.schema,
        "objects": [],
        "validity": {
            "policy_ready": True,
            "overflow": False,
            "ui_confidence": dict(
                current_type=0.97,
                next_type=0.92,
                gameplay_state=0.99,
                can_drop=0.95,
                drop_x=1.0,
            ),
        },
    }
    net = SimpleNamespace(
        geometry=g,
        camera_geometry=g,
        device="cpu",
        stream=Stream(p),
        timings={},
        _predict=lambda *_: obs,
    )
    proposer = proposal.Proposer(net, Actor(spec), "fixture")
    w, h = p.viewport
    arr = np.zeros((h, w, 3), np.uint8)
    arr[0, 0] = 255
    return (
        proposer,
        obs,
        [PublicView(arr, i / 30, "unit", p.profile_id) for i in range(4)],
    )


def test_proposal():
    s, obs, views = setup()
    action = s.propose(views, now=0.1)
    assert action.policy_ready and action.action_type == "drop"
    assert action.world_x == s.actor.spec.x(1, action.action_bin)
    assert 0 < action.normalized_x < 1 and 0 < action.confidence <= 1
    assert action.observation_confidence == 0.92
    assert action.valid_until == pytest.approx(0.35)
    assert "critic" not in dict(s.actor.named_children())
    assert s.propose(views, now=2).rejection_reason == "stale_or_future"
    assert s.propose(views[::-1], now=0.1).rejection_reason == "timestamp_gap"
    assert not s.propose(views[:3], now=0.1).policy_ready
    obs["global"]["can_drop"] = False
    assert s.propose(views, now=0.1).rejection_reason == "not_ready"
    obs["global"]["gameplay_state"] = "game_over"
    assert s.propose(views, now=0.1).rejection_reason == "terminal"


def test_no_hidden_fallback(monkeypatch):
    s, obs, views = setup()

    def never(*a, **kw):
        raise AssertionError("no action allowed")

    monkeypatch.setattr(s.actor, "forward", never)
    obs["validity"]["policy_ready"] = False
    assert s.propose(views, now=0.1).action_type == "none"
    obs["validity"]["policy_ready"] = True
    obs["global"]["current_type"] = None
    assert s.propose(views, now=0.1).action_type == "none"
    obs["global"]["current_type"] = 0

    def empty(x, **kw):
        return dict(action_mask=np.zeros((1, 8), bool))

    monkeypatch.setattr(proposal, "pack", empty)
    assert s.propose(views, now=0.1).rejection_reason == "empty_mask"


def test_reject_unverified_bytes(tmp_path):
    p = tmp_path / "model"
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        proposal.load_bundle(p, "0" * 64)


def test_camera_heartbeat_satisfies_native_watchdog(tmp_path):
    from perception.data.schemas import write_json
    from perception.training.resource_guard import read_heartbeat
    from planning.isolated import camera_heartbeat

    sample = {
        "current_allocated_memory": 3703296,
        "driver_allocated_memory": 71483392,
        "recommended_max_memory": 12713115648,
    }
    for n in (0, 4):
        msg = camera_heartbeat(100, 101, sample, 10.0, n, 2)
        write_json(tmp_path / "trainer.json", msg)
        received = read_heartbeat(tmp_path, 100, 9.0, 10.5)
        assert received["step"] == n and received["samples_s"] == n / 2
        assert {k: received[k] for k in sample} == sample
    for key in sample:
        with pytest.raises(ValueError, match="telemetry"):
            camera_heartbeat(
                100, 101, {k: v for k, v in sample.items() if k != key}, 10, 4, 2
            )


def test_rgb_v2_wait_acknowledgement_and_fixed_geometry(monkeypatch):
    from dataclasses import replace

    import torch

    from perception.contracts import WEB_RENDERER
    from planning.policy import V2, StudySpec
    from planning.public_state import preprocessing_hash

    _, obs, _ = setup()
    p = Profile(
        profile_id=WEB_RENDERER + "-unit",
        config_hash="test",
        width=6.208,
        height=8.979,
        viewport=(1920, 1080),
        board=(625 / 1920, 40 / 1080, 1295 / 1920, 1010 / 1080),
        types=2,
        spawnable=2,
        radii=(0.23, 0.30),
        type_ids=(0, 1),
        max_objects=5,
        policy_version="merge-4",
        action_bins=512,
        velocity_reference=10.0,
        hz=50,
    )
    spec = StudySpec(
        p.profile_id,
        "fixture",
        517,
        2,
        2,
        5,
        6.208,
        8.979,
        10.0,
        p.radii,
        0.01,
        50,
        version=V2,
        x_bounds=(0.444, 5.604),
        head="surface",
        wait_ticks=(3, 5, 13, 25, 50),
    )
    contract = proposal.decoder(spec)
    assert contract["bins"] == 512 and contract["action_count"] == 517
    assert contract["preprocessing_sha256"] == preprocessing_hash(spec)
    with pytest.raises(ValueError, match="motion oracle"):
        proposal.compatible(p, replace(spec, feature_set="F2"))
    obs.update(profile_id=p.profile_id)
    geom = Geometry(p, (128, 192))
    predictor = SimpleNamespace(
        geometry=geom,
        camera_geometry=geom,
        device="cpu",
        stream=Stream(p),
        timings={},
        _predict=lambda *_: obs,
    )

    class WaitFirst(torch.nn.Module):
        def forward(self, x):
            assert x["globals"][0, -3].item() == 0 and not x["global_valid"][0, -1]
            logits = torch.zeros((1, 517))
            logits[0, 514] = 10
            logits[0, 511] = 5
            return logits

    policy = WaitFirst()
    policy.spec = spec
    player = proposal.Proposer(predictor, policy, "web")
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    pixels[0, 0] = 255

    def ask(t, session="first"):
        views = [
            PublicView(pixels, t + (i - 3) * 0.04, session, p.profile_id)
            for i in range(4)
        ]
        return player.propose(views, now=t)

    first = ask(1.0)
    assert first.action_bin == 511 and first.world_x == pytest.approx(5.604)
    unconfirmed = ask(2.0)
    assert unconfirmed.action_type == "drop"
    with pytest.raises(ValueError, match="stale"):
        player.acknowledge(first)
    player.acknowledge(unconfirmed)
    assert ask(2.0).rejection_reason == "nonadvancing_observation"
    for tick in (3.0, 4.0):
        wait = ask(tick)
        assert wait.action_type == "wait" and wait.wait_ticks == 13
        assert (
            wait.world_x
            is wait.normalized_x
            is wait.action_bin
            is wait.screen_x
            is None
        )
        player.acknowledge(wait)
        with pytest.raises(ValueError):
            player.acknowledge(wait)
    drop = ask(5.0)
    assert drop.action_type == "drop" and drop.wait_ticks is None
    player.acknowledge(drop)
    assert ask(6.0, "next").action_type == "drop"
