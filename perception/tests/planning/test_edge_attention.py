"""A05S uses per-head pair logits. It remains separate from live recipes."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import matrix
from perception.data.schemas import digest
from planning.edge_candidate import FILE, candidate, public_batch
from planning.policy import Actor, ActorCritic, load_actor
from planning.set_network import Attention, EdgeBias, edge_features
from planning.study_policy import policy_for


def spec(name="a05s"):
    return policy_for(candidate(name))


def inputs(s):
    m = torch.tensor([[True, True, True, True, False]])
    x = torch.zeros(1, 5, s.features)
    x[0, 0, 4] = 1
    x[0, 1, 4] = 1
    x[0, 2, 6] = 1
    x[0, :, 0] = torch.tensor([1.0, 1.3, 2.0, 1.0, 1.0]) / s.width
    x[0, :, 1] = torch.tensor([2.0, 2.4, 4.0, 4.0, 1.0]) / s.height
    v = m[..., None].expand_as(x).clone()
    v[:, 3, 4:] = False
    return {"object_mask": m}, x, v, torch.tensor(s.radii) / s.width


def test_normalized_directed_features_all_pairs_and_unknown_type():
    s = replace(spec(), knn=1)
    b, x, v, r = inputs(s)
    e, ok = edge_features(b, x, v, s, r)
    assert ok.sum() == 6
    assert ok[0, 0, 2] and not ok[0, 0, 3] and not ok[0, 0, 4]
    assert not ok.diagonal(dim1=-2, dim2=-1).any()
    assert not e[~ok].any()
    assert e[0, 0, 1].tolist() == pytest.approx(
        [0.3 / s.width, 0.4 / s.width, 0.5 / s.width, 0.04 / s.width, 1], abs=1e-7
    )
    assert e[0, 1, 0, :2].tolist() == pytest.approx((-e[0, 0, 1, :2]).tolist())
    assert e[0, 0, 2, -1] == 0
    assert torch.equal(edge_features(b, x, v, replace(s, knn=4), r)[0], e)
    gap_free, _ = edge_features(b, x, v, replace(s, encoder="edge_no_gap"), r)
    assert not gap_free[..., 3].any()
    assert torch.equal(gap_free[..., :3], e[..., :3])
    assert not edge_features(b, x, v, replace(s, encoder="edge_control"), r)[0].any()
    v[0, 1, 0] = False
    assert edge_features(b, x, v, s, r)[1].sum() == 2


def test_global_self_padding_mask_even_after_bias_learning():
    s = spec()
    b, x, v, r = inputs(s)
    module = EdgeBias(4)
    e, m = edge_features(b, x, v, s, r)
    assert not module(e, m).any()
    with torch.no_grad():
        module.net[-1].bias.copy_(torch.arange(1, 5))
    scores = module(e, m)
    assert scores.shape == (1, 4, 6, 6)
    assert not scores[:, :, 0].any() and not scores[:, :, :, 0].any()
    assert not scores[:, :, 4:].any() and not scores[:, :, :, 4:].any()
    assert scores[0, :, 1, 2].tolist() == [1, 2, 3, 4]
    assert not scores.diagonal(dim1=-2, dim2=-1).any()


def test_head_specific_bias_is_before_softmax_and_cannot_unmask_keys():
    att = Attention(4, 2)
    z = torch.zeros(1, 3, 4)
    legal = torch.tensor([[True, True, False]])
    bias = torch.zeros(1, 2, 3, 3)
    bias[:, 0, 0, 1] = torch.log(torch.tensor(3.0))
    bias[:, :, :, 2] = 10000
    y = att(z, z, legal, True, bias=bias)
    assert y[0, 0].tolist() == pytest.approx([0.375, 0.625, 0])
    assert y[0, 1].tolist() == pytest.approx([0.5, 0.5, 0])
    with pytest.raises(ValueError, match="head"):
        att(z, z, legal, bias=bias[:, :1])


@pytest.mark.parametrize("name", ["a05s", "a05c", "a05d"])
def test_candidate_shared_weights_initial_actions_gradients_and_cache(name):
    b = public_batch()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(727)
        original = ActorCritic(spec("a02s"))
        ref_rng = torch.random.get_rng_state().clone()
        torch.manual_seed(727)
        new = ActorCritic(spec(name))
        assert torch.equal(torch.random.get_rng_state(), ref_rng)
    assert not set(json.loads(FILE.read_bytes())["variants"]) & set(matrix()["enabled"])
    weights = new.state_dict()
    assert all(torch.equal(q, weights[k]) for k, q in original.state_dict().items())
    assert sum(t.numel() for t in new.parameters()) == 99610
    old = original(b)
    outputs = new(b)
    cached = new(b, queries=new.surface_features(b))
    for a, c, d in zip(old, outputs, cached, strict=True):
        assert torch.equal(a, c) and torch.equal(a, d) and torch.isfinite(c).all()
    (outputs[0].square().mean() + outputs[1].square().mean()).backward()
    for layer in new.set_encoder.edge_bias:
        assert layer.net[-1].weight.grad.abs().sum() > 0
        assert not layer.net[0].weight.grad.any()
    assert all(x.grad is None or torch.isfinite(x.grad).all() for x in new.parameters())


def test_nonzero_edges_are_invariant_to_storage_and_roundtrip_actor(tmp_path):
    b = public_batch()
    s = spec()
    actor = Actor(s).eval()
    with torch.no_grad():
        for layer in actor.set_encoder.edge_bias:
            layer.net[-1].weight.normal_(std=0.1)
        original = actor(b)
        assert original.shape == (5, 512)
        assert torch.isfinite(original).all()
        changed = dict(b)
        n = b["objects"].size(1)
        for key in ("objects", "confidence", "feature_valid", "object_mask"):
            q = b[key].flip(1)
            changed[key] = torch.cat([q, q[:, :1]], 1)
        changed["object_mask"][:, -1] = False
        changed["objects"][:, -1] = float("nan")
        changed["confidence"][:, -1] = float("nan")
        assert changed["objects"].size(1) == n + 1
        torch.testing.assert_close(actor(changed), original, atol=1e-6, rtol=1e-5)
    target = tmp_path / "edge.pt"
    torch.save(
        dict(format="actor-only-v1", model=actor.state_dict(), spec=asdict(s)), target
    )
    restored = load_actor(target, digest(target))
    assert torch.equal(original, restored(b))


def test_released_probe_matches_registered_dimensions():
    path = Path(__file__).resolve().parents[3] / "docs/research/v01/edge-attention.json"
    measured = json.loads(path.read_bytes())
    assert measured["config"] == digest_obj(json.loads(FILE.read_bytes()))
    assert measured["optimizer_steps"] == measured["registered_jobs"] == 0
    for key in ("a05s", "a05c", "a05d"):
        v = measured["models"][key]
        assert v["perturbed_change"] > 0 and v["perturbed_permutation_max_error"] < 1e-5
        assert v["parameters"] - measured["models"]["a02s"]["parameters"] == 328
