import subprocess
import sys

import numpy as np
import pytest
import torch

from planning.learning import gae, imitation, loss, normalize
from planning.policy import (
    ActorCritic,
    PolicySpec,
    distribution,
    pack,
    tensor_inputs,
)
from planning.rollout import Worlds, collect, spec_for


def test_boundary_advantages():
    r = torch.tensor([[1.0], [1.0], [3.0], [1000.0], [1.0]])
    values = torch.zeros_like(r)
    vn = torch.tensor([[1.0], [9.0], [7.0], [900.0], [4.0]])
    term = torch.tensor([[0], [1], [0], [0], [0]], dtype=torch.bool)
    trunc = torch.tensor([[0], [0], [1], [1], [0]], dtype=torch.bool)
    ok = torch.tensor([[1], [1], [1], [0], [1]], dtype=torch.bool)
    a, v = gae(r, values, vn, term, trunc, ok, gamma=1.0, lam=1.0)
    assert a.flatten().tolist() == [3.0, 1.0, 10.0, 0.0, 5.0]
    assert torch.equal(a, v)
    assert torch.isfinite(normalize(torch.zeros(4))).all()


def test_valid_distribution_and_imitation():
    z = torch.tensor([[1.0, 50.0, 2.0]], requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    p, lp, ent = distribution(z, mask)
    assert p[0, 1] == 0 and p.sum().item() == pytest.approx(1)
    with pytest.raises(ValueError):
        distribution(z, ~torch.ones_like(mask))
    with pytest.raises(ValueError):
        imitation(
            z,
            torch.tensor([1.0]),
            mask,
            torch.tensor([[0.2, 0.1, 0.7]]),
            torch.tensor([2.0]),
            torch.tensor([True]),
        )
    obj, ce, val = imitation(
        z,
        torch.tensor([1.0]),
        mask,
        torch.tensor([[0.2, 0.0, 0.8]]),
        torch.tensor([2.0]),
        torch.tensor([False]),
    )
    obj.backward()
    assert torch.isfinite(z.grad).all() and z.grad[0, 1] == 0 and val == 0


def test_tiny_clipped_bandit():
    torch.manual_seed(11)
    logits = torch.nn.Parameter(torch.zeros(3))
    opt = torch.optim.AdamW([logits], lr=0.08)
    legal = torch.tensor([[True, False, True]]).expand(64, -1)
    for epoch in range(36):
        z = logits.unsqueeze(0).expand(64, -1)
        p, lp, _ = distribution(z.detach(), legal)
        actions = torch.multinomial(p, 1).squeeze(1)
        data = dict(
            version=epoch,
            action_mask=legal,
            actions=actions,
            advantage=normalize((actions == 2).float()),
            old_logp=lp.gather(1, actions[:, None]).squeeze(1),
            target=torch.zeros(64),
        )
        with pytest.raises(ValueError):
            loss(z, torch.zeros(64), data, version=epoch + 1)
        obj, stats = loss(z, torch.zeros(64), data, version=epoch)
        opt.zero_grad()
        obj.backward()
        opt.step()
    assert p[0, 2] > 0.95 and torch.isfinite(stats).all()


@pytest.mark.parametrize("head", ["flat", "query"])
def test_empty_permutation_and_unknown(head):
    torch.manual_seed(42)
    p = PolicySpec(
        "test",
        "sha",
        7,
        4,
        2,
        8,
        7.0,
        10.0,
        10.0,
        (0.2, 0.4, 0.6, 0.8),
        0.01,
        120,
        head=head,
    )
    m = ActorCritic(p)
    x = dict(
        objects=np.zeros((2, 8, 8), np.float32),
        object_mask=np.zeros((2, 8), bool),
        danger_timer=np.zeros(2),
        action_mask=np.ones((2, 7), bool),
    )
    x["global"] = np.zeros((2, 7), np.float32)
    x["global"][:, [0, 3, -2]] = 1
    x["objects"][1, 2, [0, 1, 5]] = [0.5, 0.3, 1.0]
    x["objects"][1, 4, [0, 1, 4]] = [0.2, 0.4, 1.0]
    x["object_mask"][1, [2, 4]] = 1
    before = m(tensor_inputs(pack(x)))
    for k in ("object_mask", "objects"):
        x[k] = x[k][:, ::-1].copy()
    x["objects"][~x["object_mask"]] = np.nan
    after = m(tensor_inputs(pack(x)))
    for a, b in zip(before, after):
        assert torch.isfinite(b).all() and torch.allclose(a, b, atol=1e-6)
    assert (
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import sys;from planning.policy import Actor;print([k for k in sys.modules if k in ('merge_sim','planning.search')])",
            ],
            text=True,
        ).strip()
        == "[]"
    )


def test_vector_reset_resume():
    pytest.importorskip("merge_sim")
    p = spec_for()
    w = Worlds(4, 2, 77)
    net = ActorCritic(p)
    cfg = {"gamma": 0.995, "gae_lambda": 0.95, "reward_scale": 32.0}
    data = collect(w, net, 98, 3, cfg)
    assert data.finals and (data.raw["policy_version"] == 3).all()
    assert all(not a["action_mask"].any() for a in data.finals.values())
    v = Worlds(4, 1, 77, w.state())
    for k in v.obs:
        assert np.array_equal(v.obs[k], w.obs[k])
    for _ in range(3):
        actions = np.arange(4)
        v.advance(actions)
        w.advance(actions)
        assert v.state()["hashes"] == w.state()["hashes"]
