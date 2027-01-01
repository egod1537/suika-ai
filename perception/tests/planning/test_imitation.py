import numpy as np
import torch

from planning.imitation import Blocks, normalization, ranking
from planning.learning import imitation
from planning.policy import ActorCritic, PolicySpec, pack, tensor_inputs


class Example:
    length = 2720
    items = range(17)

    def load(self, i):
        start = i * 160
        return dict(
            step=np.arange(start, start + 160),
            remaining_return=np.array([3.0, 4000.0] * 80),
            return_valid=np.array([True, False] * 80),
        )


def test_block_mixing_and_train_scale():
    ds = Blocks(Example(), cache_mib=0)

    def epoch(seed):
        return np.concatenate([b["step"] for b in ds.batches(128, seed)])

    ordered = epoch(None)
    assert np.array_equal(ordered, np.arange(ds.count))
    assert np.array_equal(epoch(123), epoch(123))
    assert np.array_equal(np.sort(epoch(444)), ordered)
    assert not np.array_equal(epoch(222), ordered)
    assert normalization(ds, lambda _: None) == dict(
        value_mean=3.0, reward_scale=1.0, known_returns=1360
    )


def test_unvisited_not_ranked():
    z = torch.zeros((1, 4), requires_grad=True)
    aux = ranking(
        z,
        torch.tensor([[0]]),
        torch.tensor([[9.0, 8.0, 8.0, -10.0]]),
        torch.tensor([[2, 1, 4, 0]]),
        torch.tensor([[0.0, 1.0, 0.0, 0.0]]),
    )
    aux.backward()
    assert z.grad[0, 0] < 0 and z.grad[0, 3] == 0 and z.grad[0, 2] > z.grad[0, 1] > 0


def test_tiny_imitation_overfit():
    torch.manual_seed(311)
    spec = PolicySpec(
        "test", "test", 3, 2, 2, 1, 7.0, 10.0, 10.0, (0.2, 0.4), 0.01, 120, hidden=64
    )
    model = ActorCritic(spec)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    obs = dict(
        objects=np.zeros((2, 1, 6), np.float32),
        object_mask=np.zeros((2, 1), bool),
        danger_timer=np.zeros(2),
        action_mask=np.ones((2, 3), bool),
    )
    obs["global"] = np.zeros((2, 7), np.float32)
    obs["global"][:, [2, 5]] = 1
    obs["global"][0, 0] = obs["global"][1, 1] = 1
    x = tensor_inputs(pack(obs))
    pi = torch.tensor([[0.80, 0.2, 0.0], [0.0, 0.25, 0.75]])
    for _ in range(85):
        z, v = model(x)
        loss, ce, huber = imitation(
            z,
            v,
            x["action_mask"],
            pi,
            torch.tensor([-1.0, 1.0]),
            torch.ones(2, dtype=torch.bool),
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    assert torch.max(abs(z.softmax(-1) - pi)) < 0.04
    assert huber.item() < 0.01
