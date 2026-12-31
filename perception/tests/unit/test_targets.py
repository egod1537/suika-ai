from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from perception.contracts import Label
from perception.data.transforms import Geometry, inputs, reflect
from perception.models.decoder import decode
from perception.models.loss import losses, targets
from perception.models.model import PerceptionModel
from perception.models.ui_heads import PanelPool


def test_exact_mps_pool_bins_and_gradients():
    x = torch.randn(3, 48, 4, 12, requires_grad=True)
    ref = torch.nn.functional.adaptive_avg_pool2d(x, (2, 8))
    result = PanelPool()(x)
    weights = torch.randn_like(result)
    g1 = torch.autograd.grad(ref, x, weights)[0]
    g2 = torch.autograd.grad(result, x, weights)[0]
    torch.testing.assert_close(result, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(g2, g1, rtol=1e-6, atol=1e-6)


def test_transform_and_reflection(profile):
    g = Geometry(profile, (144, 144))
    np.testing.assert_allclose(g.unproject(*g.project(1.3, 8.2)), (1.3, 8.2))
    assert g.project(0, 10)[1] < g.project(0, 0)[1]
    assert g.project(0, 5)[0] > 0
    o = Label(3, 2, 1, 9, 0.4, 2, -3, 0.2, 0.6)
    mirrored = reflect(o, profile.width)
    assert (mirrored.x, mirrored.vx, mirrored.vy, mirrored.omega) == (6.2, -2, -3, -0.6)


def test_target_roundtrip_and_collision(profile):
    g = Geometry(profile, (144, 200))
    objs = [
        Label(1, 0, 1, 1, 0.2, 1, -4),
        Label(2, 3, 4, 4, 0.7, None, None, omega=22.0),
    ]
    y = targets(objs, {}, g)
    hm = y["heatmap"]
    assert hm.eq(1).sum() == 2 and y["valid"].sum() == 2
    out = {
        key: y[key][None]
        for key in ("center_offset", "log_radius", "velocity", "omega")
    }
    out["class_center_logits"] = torch.where(hm == 1, 10.0, -10.0)[None]
    decoded, flags = decode(out, g)
    assert not flags["overflow"]
    for q, o in zip(sorted(decoded, key=lambda v: v["type_id"]), objs):
        np.testing.assert_allclose(
            q["center_xy"], [o.x / profile.width, o.y / profile.height]
        )
        assert q["radius_normalized"] == pytest.approx(o.radius / profile.width)
        assert not q["omega_valid"]
    np.testing.assert_allclose(decoded[0]["velocity_xy"], [1, -4])
    collision = targets([objs[0], replace(objs[0], type_id=2, entity_id=4)], {}, g)
    assert collision["collisions"] == 1 and collision["valid"].sum() == 0
    assert collision["heatmap"].eq(1).sum() == 2
    assert y["velocity_mask"].sum() == 1 and y["omega_mask"].sum() == 0


@pytest.mark.parametrize("size", [(288, 400), (216, 300), (144, 200)])
def test_shapes_and_empty_mask(profile, baseline, size):
    model = PerceptionModel(profile)
    g = Geometry(profile, size)
    with torch.no_grad():
        frame = np.zeros((200, 144, 3), np.uint8)
        data = inputs([frame], [1.0], g)
        assert data["temporal_valid_mask"].tolist() == [False, False, False, True]
        out = model(**default_collate([data]))
        assert out["class_center_logits"].shape == (1, 8, size[1] // 4, size[0] // 4)
        y = default_collate([targets([], {}, g)])
        total, parts = losses(out, y, baseline["loss"])
        assert total.isfinite() and parts["heatmap"] > 0
        assert all(v == 0 for k, v in parts.items() if k != "heatmap")
    with pytest.raises(ValueError):
        inputs([frame, frame], [0.2, 0.2], g)
