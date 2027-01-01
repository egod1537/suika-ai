"""PPO may reuse geometry from the sampled observation across minibatches."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from planning.evaluation import actor_copy
from planning.policy import ActorCritic, tensor_inputs
from planning.ppo import update
from planning.rollout import Worlds, collect, spec_for


def learner(net, cfg):
    model = copy.deepcopy(net)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    return SimpleNamespace(
        model=model,
        opt=opt,
        schedule=torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1),
        device="cpu",
        step=0,
        cfg=cfg,
    )


@pytest.mark.parametrize("head", ["surface", "neighbors"])
def test_cached_spatial_features_reproduce_rollout_and_gradients(head):
    torch.manual_seed(311)
    spec = spec_for(head)
    cfg = dict(
        gamma=0.995,
        gae_lambda=0.95,
        reward_scale=48.0,
        observable=True,
        clip=0.2,
        grad_clip=0.5,
        value_coef=0.5,
        entropy_coef=0.01,
        target_kl=0.02,
        update_epochs=2,
        minibatch=16,
    )
    model = ActorCritic(spec)
    a = learner(model, cfg)
    b = learner(model, cfg | {"cache_spatial": True})
    histories = []
    batches = []
    for t in (a, b):
        torch.manual_seed(177)
        worlds = Worlds(4, 1, 123, spec=spec)
        result = collect(worlds, model, 12, 22, t.cfg)
        batches.append(result)
        histories.append(worlds.state())
        torch.manual_seed(999)
        update(t, result, 22)
    raw, cached = batches
    assert histories[0] == histories[1]
    assert raw.queries is None and raw.metrics["cache_bytes"] == 0
    assert cached.queries.shape == (48, 512, model.spatial.in_features)
    assert cached.metrics["cache_bytes"] == cached.queries.numel() * 4
    assert not cached.queries.requires_grad
    for k in raw.raw:
        np.testing.assert_array_equal(raw.raw[k], cached.raw[k])
    for k in raw.samples:
        torch.testing.assert_close(raw.samples[k], cached.samples[k])
    for k, v in a.model.state_dict().items():
        torch.testing.assert_close(v, b.model.state_dict()[k], atol=2e-6, rtol=1e-5)
    assert a.step == b.step == 6
    assert not torch.equal(b.model.spatial.weight, model.spatial.weight)
    x = tensor_inputs(cached.inputs)
    # Optional training data cannot bypass the public actor's observation adapter.
    actor = actor_copy(model)
    torch.testing.assert_close(actor(x), actor(x | {"queries": torch.zeros(1)}))
    with pytest.raises(ValueError, match="feature shape"):
        model(x, queries=cached.queries[:, :-1])
    with pytest.raises(ValueError, match="cache mismatch"):
        update(b, raw, 22)
    with pytest.raises(ValueError, match="version"):
        update(b, cached, 23)


def test_spatial_cache_filters_each_excluded_transition(monkeypatch):
    torch.manual_seed(817)
    spec = spec_for("surface")
    model = ActorCritic(spec)
    worlds = Worlds(2, 1, 42, spec=spec)
    advance = worlds.advance

    def drop_first_slot(actions):
        r, term, trunc, valid, info, ended = advance(actions)
        valid[0] = False
        return r, term, trunc, valid, info, ended

    monkeypatch.setattr(worlds, "advance", drop_first_slot)
    cfg = dict(
        gamma=0.995,
        gae_lambda=0.95,
        reward_scale=48.0,
        observable=True,
        cache_spatial=True,
    )

    def jitter(x):
        x["objects"] = x["objects"].copy()
        x["objects"][..., 0] += 0.02
        return x

    batch = collect(worlds, model, 8, 5, cfg, perturb=jitter)
    assert batch.metrics["invalid"] == 8 and len(batch.queries) == 8
    torch.testing.assert_close(
        batch.queries, model.surface_features(tensor_inputs(batch.inputs))
    )
    with pytest.raises(ValueError, match="unsupported spatial cache"):
        collect(worlds, model, 1025, 0, cfg)
