import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from perception.adapters.display import Display, profile_from_env
from perception.adapters.external_observation import PublicView, view_issue
from perception.adapters.policy_state import policy_state
from perception.adapters.simulator import SimulatorAdapter, _check_observation
from perception.data.provider_simulator import SimulatorProvider
from perception.data.transforms import Geometry

merge_sim = pytest.importorskip("merge_sim")
ROOT = Path(__file__).resolve().parents[2]


def settings(name):
    cfg = yaml.safe_load((ROOT / "configs/dataset_actual.yaml").read_text())
    cfg["simulator"] = str(ROOT.parent / "configs" / f"{name}.json")
    return cfg


@pytest.mark.parametrize("name,step", [("steam-classic", 2), ("default", 4)])
def test_replay_and_camera(name, step):
    provider = SimulatorProvider(settings(name))
    assert provider.stride == step

    def capture():
        result = []
        for f in provider.stream(0, 10):
            assert (
                f.tick == f.label_tick and f.timestamp == f.tick / provider.profile.hz
            )
            assert not any(
                key in json.dumps(f.metadata()) for key in ["rng_state", "future_token"]
            )
            result.append((f.tick, f.metadata(), f.rgb[::16, ::16].tobytes()))
        for i in provider.starts:
            assert np.all(np.diff([v[0] for v in result[i : i + 4]]) == step)
        return result

    assert capture() == capture()


def test_active_frame_alignment_and_policy():
    cfg = settings("steam-classic")
    e = merge_sim.Simulator(cfg["simulator"])
    e.reset(91)
    p = profile_from_env(
        e, json.loads(Path(cfg["simulator"]).read_bytes()), cfg["layout"]
    )
    cam = SimulatorAdapter(e, p, episode_id="cold", seed=91)
    a = cam.capture()
    assert a.ui["can_drop"] and not a.objects
    e.begin_decision(17)
    e.tick()
    before = e.state_hash()
    b = cam.capture()
    assert b.ui["current_type"] is None and not b.ui["valid"]["current_type"]
    assert len(b.objects) == 1 and b.objects[0].vy < 0 and not b.ui["can_drop"]
    assert e.state_hash() == before and np.array_equal(b.rgb, cam.capture().rgb)
    image, coverage = Display(p).render(e.frame_state(), visibility=False)
    assert not coverage and np.array_equal(image, b.rgb)
    for wh in [(128, 192), (256, 384), (384, 576)]:
        g = Geometry(p, wh)
        assert g.project(1, 1)[1] > g.project(1, 2)[1]
        for pair in [(0, 0), (p.width, p.height), (1.27, 0.341)]:
            np.testing.assert_allclose(g.unproject(*g.project(*pair)), pair, atol=1e-7)
    obj = b.objects[0]
    obs = dict(
        profile_id=p.profile_id,
        schema_version=p.schema,
        objects=[
            dict(
                track_id=1,
                type_id=obj.type_id,
                center_xy=[obj.x / p.width, obj.y / p.height],
                velocity_xy=[obj.vx, obj.vy],
                confidence=0.95,
                radius_normalized=obj.radius / p.width,
            )
        ],
        validity=dict(policy_ready=True, overflow=False),
    )
    obs["global"] = b.ui.copy()
    state = policy_state([obs], p)
    target = e.observe()
    assert state["objects"].shape == (1, 128, 15)
    np.testing.assert_allclose(state["objects"][0], target["objects"], atol=1e-6)
    np.testing.assert_array_equal(state["action_mask"][0], target["action_mask"])
    valid = state["global_valid"][0]
    np.testing.assert_allclose(
        state["global_features"][0, valid], target["global"][valid], atol=1e-6
    )
    assert (
        not valid[-1]
        and not state["danger_valid"].any()
        and not state["policy_ready"].any()
    )
    obs["global"]["current_type"] = p.spawnable
    assert not policy_state([obs], p)["global_valid"][0, : p.spawnable].any()
    target["objects"][0, 3] += 1
    with pytest.raises(ValueError, match="mismatch"):
        _check_observation(e.frame_state(), target, p)
    with pytest.raises(ValueError, match="clock"):
        replace(b, timestamp=10.0).validate(p)
    view = PublicView(b.rgb, b.timestamp, "test", p.profile_id)
    assert not view_issue(view, p)
    for bad in (
        replace(view, dpr=2),
        replace(view, pixel_format="BGR"),
        replace(view, rgb=b.rgb[::-1]),
        replace(view, loading=True),
        replace(view, timestamp=-1.0),
        replace(view, rgb=np.zeros_like(b.rgb)),
    ):
        assert view_issue(bad, p)


def test_public_roi_and_template_baseline():
    from perception.data.regions import extract
    from perception.inference.panel import PANEL_SIZES, recognize
    from perception.inference.predictor import Predictor
    from perception.inference.refine import fit_circles
    from perception.models.model import PerceptionModel

    env = SimulatorProvider(settings("steam-classic"))
    p = env.profile
    camera = Geometry(p, (384, 576))
    raw = Predictor(PerceptionModel(p), p, (128, 192), threshold=0.99, refine=True)
    cropped = Predictor(raw.model, p, (128, 192), threshold=0.99, refine=True)
    count = 0
    for snap in env.stream(3, 4):
        frame = extract(snap.rgb, camera)
        for size in (None, [(96, 32)] * 4, PANEL_SIZES):
            ui, _ = recognize(frame.ui, p, size)
            for key, value in ui.items():
                if key == "drop_x":
                    assert value == pytest.approx(snap.ui[key], abs=0.006)
                else:
                    assert value == snap.ui[key]
        first = raw(PublicView(snap.rgb, snap.timestamp, "sample", p.profile_id))
        second = cropped.from_regions(frame, snap.timestamp, "sample")
        assert first == second
        count += 1
    assert count == 7
    # A uniform image does not contain a usable circle. Keep the prediction.
    proposal = dict(center_xy=[0.1, 0.9], radius_normalized=0.1)
    fit_circles([proposal], np.zeros_like(frame.board), 1)
    assert not proposal["circle_refined"] and proposal["center_xy"] == [0.1, 0.9]
    black = frame.ui.copy()
    black[:] = 0
    ui, _ = recognize(black, p)
    assert all(value is None for value in ui.values())
