"""The 512-way actor uses only the camera contract and public coordinates."""

import numpy as np
import torch

from planning.policy import Actor, distribution, pack, tensor_inputs
from planning.rollout import Worlds, spec_for


def test_web_head_is_full_resolution_permutation_invariant_and_public():
    spec = spec_for("surface")
    assert spec.actions == 512 and spec.hold_ticks == 16
    assert len({round(960 + 108 * (spec.x(0, a) - 3.104)) for a in range(512)}) == 512
    assert spec.x(0, 1) == spec.x(4, 1)
    actor = Actor(spec).eval()
    batch = Worlds(4, 2, 114, spec=spec)
    blank = tensor_inputs(pack(batch.obs, observable=True))
    assert torch.isfinite(actor(blank)).all()
    for a in ([0, 110, 355, 511], [511, 450, 256, 0], [257, 14, 188, 300]):
        batch.advance(np.array(a))
    x = tensor_inputs(pack(batch.obs, observable=True))
    with torch.no_grad():
        a = actor(x)
        for k in ("objects", "object_mask", "feature_valid", "confidence"):
            x[k] = x[k].flip(1)
        x["globals"][:, -3] = float("nan")
        second = actor(x)
    assert a.shape == (4, 512)
    torch.testing.assert_close(a, second, rtol=1e-5, atol=1e-6)
    x["action_mask"][:, :510] = False
    p = distribution(a, x["action_mask"])[0]
    assert not p[:, :510].any()
    assert (p[:, 510:] > 0).all()
    state = batch.state()
    other = Worlds(4, 3, 114, state, spec=spec)
    for world in [batch, other]:
        world.advance(np.array([450, 511, 257, 256]))
    assert batch.state() == other.state()
