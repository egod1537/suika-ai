import os
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from experiment_runtime.studies import matrix, resolve
from perception.data.schemas import digest
from planning.policy import (
    Actor,
    ActorCritic,
    distribution,
    load_actor,
    pack,
    spec_from_dict,
    tensor_inputs,
)
from planning.public_state import preprocessing_hash, visible
from planning.study_policy import policy_for


def sample(name, rows=(0, 1, 9), motion=None):
    spec = policy_for(resolve(matrix(), name, "pilot"))
    n = len(rows)
    g = np.zeros((n, spec.globals), np.float32)
    g[:, [1, 6, -2]] = 1.0
    rng = np.random.default_rng(30)
    mask = np.arange(spec.cap)[None] < np.asarray(rows)[:, None]
    x = rng.random((*mask.shape, 4 + spec.types), dtype=np.float32)
    x[:, :, 4:] = np.eye(spec.types, dtype=np.float32)[
        rng.integers(spec.types, size=mask.shape)
    ]
    b = pack(
        {
            "objects": x,
            "object_mask": mask,
            "global": g,
            "action_mask": np.ones((n, 512), bool),
        },
        observable=True,
    )
    b["objects"][~mask] = np.nan
    b["globals"][:, [-1, -3]] = np.nan
    b["secret_seed"] = 17
    return spec, b, visible(b, spec, armed=np.asarray(rows) > 0, motion=motion)


@pytest.mark.parametrize(
    "name",
    [
        "a01",
        "a02",
        "a03",
        "a04",
        "a00p",
        "a01s",
        "a02s",
        "a03s",
        "a04s",
        "t01",
        "t04",
        "f00",
        "f02",
        "f03",
        "s01",
        "s02",
        "s03",
        "s04",
        "h03",
        "l01",
        "l02",
        "v01",
    ],
)
def test_network_public_contract(tmp_path, name):
    torch.manual_seed(42)
    spec, _, batch = sample(name)
    assert spec == spec_from_dict(asdict(spec))
    assert "secret_seed" not in batch
    assert np.isfinite(batch["globals"]).all()
    assert not batch["global_valid"][:, [-1, -3]].any()
    x = tensor_inputs(batch)
    net = ActorCritic(spec)
    logits, value = net(x)
    assert logits.shape == (3, spec.actions) and value.shape == (3,)
    prob, _, _ = distribution(logits, x["action_mask"])
    assert value.isfinite().all() and not prob[0, 512:].any()
    torch.testing.assert_close(prob.sum(1), torch.ones(3))
    if name == "t01":
        assert prob.shape[1] == 517 and prob[-1, -5:].min() > 0
        assert all(spec.x(0, a) == spec.original().x(0, a) for a in (0, 1, 255, 511))
        with pytest.raises(ValueError):
            spec.x(0, 512)
    if name == "f00":
        assert not x["feature_valid"][..., 2:4].any()
    (value.mean() + logits.square().mean()).backward()
    assert any(w.grad is not None for w in net.parameters())
    assert all(w.grad is None or w.grad.isfinite().all() for w in net.parameters())
    for k in (
        "objects",
        "feature_valid",
        "object_mask",
        "confidence",
        "motion",
        "motion_valid",
    ):
        if k in x:
            x[k] = x[k].flip(1)
    mirrored, estimate = net(x)
    torch.testing.assert_close(logits, mirrored, atol=1e-6, rtol=2e-5)
    torch.testing.assert_close(value, estimate, atol=1e-6, rtol=2e-5)
    if name in ("a03", "a03s"):
        direct, ctx = net._query_outputs(x, chunk=512)
        torch.testing.assert_close(mirrored, direct, atol=1e-6, rtol=1e-5)
        maps, _ = net._query_outputs(x, explain=True)
        assert maps.shape == (3, 512, 10) and not maps[0, :, 1:].any()
        torch.testing.assert_close(maps.sum(-1), torch.ones(3, 512))
    if name == "h03":
        assert net(x, labels=True)[2].shape == (3, 2)
    from planning.evaluation import actor_copy

    actor = actor_copy(net)
    assert not any(k.startswith(("auxiliary.", "critic.")) for k in actor.state_dict())
    path = tmp_path / "actor.pt"
    torch.save(
        dict(format="actor-only-v1", model=actor.state_dict(), spec=asdict(spec)), path
    )
    torch.testing.assert_close(mirrored, load_actor(path, digest(path))(x))
    if os.environ.get("SUIKA_STUDY_DEVICE") == "mps":
        xa = {k: v.to("mps") for k, v in x.items()}
        other = net.to("mps")
        other.zero_grad()
        pred, values = other(xa)
        (values.mean() + pred.mean()).backward()
        torch.testing.assert_close(pred.cpu(), mirrored, rtol=1.0e-3, atol=5.0e-5)
        torch.testing.assert_close(values.cpu(), estimate, rtol=2.0e-3, atol=2.0e-4)


@pytest.mark.parametrize(
    "name",
    ["a01", "a02", "a03", "a04", "l01", "l02", "a00p", "a01s", "a02s", "a03s", "a04s"],
)
def test_full_capacity(name):
    spec, batch, x = sample(name, [128])
    with torch.no_grad():
        logits = Actor(spec)(tensor_inputs(x))
        assert logits.isfinite().all()
        spec = replace(spec, wait_ticks=(3, 5, 13, 25, 50), hold_ticks=0, actions=517)
        y = visible(batch, spec, armed=True, successive=2)
        full = Actor(spec)(tensor_inputs(y))
        assert full.shape == (1, 517) and not y["action_mask"][:, 512:].any()
    with pytest.raises(ValueError):
        visible(batch | dict(object_mask=np.ones((1, 129), bool)), spec)


def test_invalid_and_unknown_are_not_zero_velocity():
    spec, b, x = sample("f03", [3])
    assert not x["motion_valid"].any()
    v = visible(
        b, spec, motion=(np.zeros((1, 128, 6), np.float32), np.ones((1, 128, 6), bool))
    )
    assert v["motion_valid"][:, :3].all() and not v["motion_valid"][:, 3:].any()
    assert preprocessing_hash(spec) != preprocessing_hash(
        replace(spec, feature_set="F1")
    )
    b["objects"][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        visible(b, spec)


def test_surface_value_is_a_critic_only_residual():
    from planning.contours import ProfileValue

    spec, _, batch = sample("v01")
    x = tensor_inputs(batch)
    torch.manual_seed(173)
    net = ActorCritic(spec)
    torch.manual_seed(173)
    baseline = ActorCritic(spec.original())
    with torch.no_grad():
        q = net.surface_features(x)
    base_logits, base_value = baseline(x)
    logits, value = net(x, queries=q)
    torch.testing.assert_close(logits, base_logits)
    torch.testing.assert_close(value, base_value)
    value.sum().backward()
    assert net.critic.weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.critic.weight.fill_(0.1)
    logits, value = net(x)
    torch.testing.assert_close(logits, base_logits)
    assert not torch.allclose(value, base_value)
    torch.testing.assert_close(net(x, queries=q)[1], value)

    mask = x["action_mask"].clone()
    mask[0].fill_(False)
    mask[1, 5:].fill_(False)
    clean = ProfileValue.summary(q, mask)
    assert clean.shape == (3, 51) and not clean[0].any()
    torch.testing.assert_close(
        clean, ProfileValue.summary(q.masked_fill(~mask[..., None], float("nan")), mask)
    )
    torch.testing.assert_close(clean[1, :17], q[1, :5].mean(0))
    old = asdict(spec)
    old.pop("value_context")
    assert spec_from_dict(old).value_context == "pooled"
    with pytest.raises(ValueError):
        replace(spec, value_context="hidden")


def test_wait_initialization_changes_only_the_five_learnable_biases():
    from planning.ppo import initialize_wait

    m = matrix()
    study = resolve(m, "t03", "pilot")
    spec, _, batch = sample("t03")
    net = ActorCritic(spec)
    initial = {k: v.clone() for k, v in net.state_dict().items()}
    initialize_wait(net, study["ppo"]["initial_wait_mass"])
    assert [
        k for k, v in net.state_dict().items() if not torch.equal(v, initial[k])
    ] == ["wait.bias"]
    z = torch.cat((torch.zeros(512), net.wait.bias))
    assert torch.softmax(z, 0)[-5:].sum().item() == pytest.approx(0.1)
    x = tensor_inputs(batch)
    drop = net(x)[0]
    p = distribution(drop, x["action_mask"])[0]
    assert p[0, 512:].sum() == 0.0 and 0.09 < p[1, 512:].sum() < 0.11
    assert resolve(m, "t02", "pilot")["ppo"]["discount"] == "time"
    assert policy_for(resolve(m, "t02", "pilot")) == spec.original()
    m["variants"]["t02"]["ppo.initial_wait_mass"] = 0.1
    with pytest.raises(ValueError, match="wait mass"):
        resolve(m, "t02", "pilot")


def test_long_fixed_wait_is_a_non_deployable_control():
    from perception.data.provider_web import web_profile
    from planning.proposal import compatible

    spec, _, batch = sample("t04")
    assert spec.actions == 512 and spec.hold_ticks == 50 and not spec.wait_ticks
    assert batch["action_mask"].shape == (3, 512)
    normal = replace(spec, hold_ticks=16)
    assert preprocessing_hash(spec) != preprocessing_hash(normal)
    compatible(web_profile(), normal)
    with pytest.raises(ValueError, match="timing control"):
        compatible(web_profile(), spec)
    with pytest.raises(ValueError):
        replace(spec, hold_ticks=0)
    m = matrix()
    m["variants"]["t04"]["env.hold_mode"] = "drop_wait"
    with pytest.raises(ValueError):
        resolve(m, "t04", "pilot")


@pytest.mark.parametrize("name", ["a01s", "a02s", "a03s", "a04s"])
def test_spatial_control_uses_the_identical_512_by_17_queries(name):
    spec, _, batch = sample(name)
    x = tensor_inputs(batch)
    base = Actor(spec.original())
    net = ActorCritic(spec)
    q = net.surface_features(x)
    assert q.shape == (3, 512, 17)
    torch.testing.assert_close(q, base.surface_features(x), atol=0, rtol=0)
    out = net(x)
    cached = net(x, queries=q)
    torch.testing.assert_close(out, cached)
    with pytest.raises(ValueError, match="cached spatial"):
        net(x, queries=q[:, :511])
    with torch.no_grad():
        net.spatial.weight.fill_(0.025)
    # Actor-only inference never takes query tensors supplied by a caller.
    from planning.evaluation import actor_copy

    actor = actor_copy(net)
    torch.testing.assert_close(
        actor(x), actor(x | dict(queries=torch.full_like(q, 1e6)))
    )
    assert not torch.equal(net(x)[0], net(x, queries=torch.zeros_like(q))[0])


def test_added_query_features_have_zero_initial_effect_then_receive_gradient():
    basic, _, batch = sample("a03")
    x = tensor_inputs(batch)
    torch.manual_seed(79)
    control = ActorCritic(basic)
    torch.manual_seed(79)
    model = ActorCritic(replace(basic, head="surface_query"))
    assert dict(model.named_parameters()).keys() - dict(
        control.named_parameters()
    ).keys() == {"spatial.weight"}
    assert dict(model.named_buffers()).keys() - dict(
        control.named_buffers()
    ).keys() == {"points", "radii"}
    torch.testing.assert_close(control(x), model(x), rtol=0, atol=0)
    model(x)[0].mean().backward()
    assert model.spatial.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        replace(model.spec, encoder="gnn")
    m = matrix()
    m["variants"]["a03s"]["model.cache_spatial"] = False
    with pytest.raises(ValueError, match="spatial cache"):
        resolve(m, "a03s", "pilot")
