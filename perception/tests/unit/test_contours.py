"""Check the profile extension in public coordinates, including the empty board."""

from dataclasses import asdict, replace

import pytest
import torch

from planning.contours import ProfileLayer, sides
from planning.policy import V2, ActorCritic, StudySpec, spec_from_dict
from planning.public_state import preprocessing_hash


def fixture(head):
    s = StudySpec(
        "classic-web-512-fixture",
        "fixture",
        512,
        5,
        3,
        10,
        6.0,
        9.0,
        10.0,
        (0.2, 0.3, 0.4, 0.5, 0.6),
        0.01,
        50,
        version=V2,
        x_bounds=(0.4, 5.6),
        hold_ticks=16,
        head=head,
    )
    x = torch.zeros(2, s.cap, s.features)
    x[1, :4, :2] = torch.tensor([[0.23, 0.25], [0.43, 0.5], [0.61, 0.41], [0.84, 0.73]])
    x[1, torch.arange(4), [4, 5, 6, 7]] = 1
    m = x[..., 4:].sum(-1) > 0
    g = torch.zeros(2, s.globals)
    g[:, [1, 5, -2]] = 1
    b = dict(
        objects=x,
        object_mask=m,
        feature_valid=m[..., None].expand_as(x),
        confidence=m.float(),
        danger=torch.zeros(2),
        danger_valid=torch.zeros(2, dtype=torch.bool),
        globals=g,
        global_valid=torch.ones_like(g, dtype=torch.bool),
        action_mask=torch.ones(2, 512, dtype=torch.bool),
    )
    return s, b


@pytest.mark.parametrize("name", ["flanks", "profile"])
def test_cached_queries_match_actor_and_gradients(name):
    s, b = fixture(name)
    assert s == spec_from_dict(asdict(s))
    assert preprocessing_hash(s) != preprocessing_hash(replace(s, head="surface"))
    model = ActorCritic(s)
    features = model.surface_features(b)
    assert (
        features.shape == (2, 512, 32 if name == "flanks" else 17)
        and features.isfinite().all()
    )
    with torch.no_grad():
        logits, value = model(b)
    cached, v = model(b, queries=features)
    torch.testing.assert_close(cached, logits)
    torch.testing.assert_close(v, value)
    (cached.square().mean() + v.square().mean()).backward()
    assert all(
        t.grad is not None and t.grad.isfinite().all() for t in model.parameters()
    )
    # A dictionary supplied by an application cannot inject a precomputed geometry.
    torch.testing.assert_close(
        model(b | dict(queries=torch.full_like(features, float("nan"))))[0], logits
    )
    with pytest.raises(ValueError):
        model(b, queries=features[:, :, :-1])


def test_side_comparison_does_not_bridge_walls():
    x = torch.arange(5).view(1, 5, 1)
    left, right = sides(x, 2)
    assert left.flatten().tolist() == [0, 0, 0, 1, 2]
    assert right.flatten().tolist() == [2, 3, 4, 4, 4]
    with pytest.raises(ValueError):
        sides(x, 0)
    p = ProfileLayer(fixture("profile")[0])
    z = torch.randn(4, 512, 32)
    torch.testing.assert_close(p(z.flip(1)).flip(1), p(z))


def test_mirrored_profile_and_empty_ties():
    s, b = fixture("flanks")
    actor = ActorCritic(s)
    base = actor.surface_features(b)
    assert not base[0, :, 17:].any()
    b["objects"][..., 0] = 1 - b["objects"][..., 0]
    mirrored = actor.surface_features(b).flip(1)
    torch.testing.assert_close(mirrored[:, :, 17:], base[:, :, 17:], atol=2e-5, rtol=0)
    b["objects"][~b["object_mask"]] = float("nan")
    x = actor.surface_features(b)
    torch.testing.assert_close(x.flip(1), mirrored)
    # Coincident silhouettes must not depend on array order.
    b["objects"][1, 0, :] = b["objects"][1, 1, :]
    x = actor.surface_features(b)
    rev = {
        k: v.flip(1)
        if k in ("objects", "object_mask", "feature_valid", "confidence")
        else v
        for k, v in b.items()
    }
    torch.testing.assert_close(actor.surface_features(rev), x)
