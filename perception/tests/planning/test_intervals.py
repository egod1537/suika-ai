import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiment_runtime.studies import matrix, resolve
from planning.intervals import components, delayed_labels, dispatch, legal_mask
from planning.learning import gae


def timed():
    m = matrix()
    m["ppo"]["reference_ticks"] = 10
    return resolve(m, "t01", "pilot")


def test_action_contract():
    env = timed()["env"]
    mask = legal_mask(np.ones((4, 512), bool), env, [0, 1, 1, 3], [0, 0, 1, 2])
    assert mask.shape == (4, 517)
    assert mask[:, 512:].all(1).tolist() == [False, True, True, False]
    assert dispatch([0, 512, 516, 511], mask, env) == [
        (0, None),
        (None, 3),
        (None, 50),
        (511, None),
    ]
    for invalid in (
        [512, 1, 2, 3],
        [0, 512, 516, 512],
        [-1, 512, 516, 510],
        [0, 517, 1, 2],
    ):
        with pytest.raises(ValueError):
            dispatch(invalid, mask, env)
    with pytest.raises(ValueError):
        legal_mask(np.zeros(512), env, 3, 0)
    assert not legal_mask(np.zeros(512), env, 3, 0, alive=False).any()
    mask = legal_mask(np.ones(512), env, 3, 0)
    mask[42] = False
    with pytest.raises(ValueError):
        dispatch([42], mask[None], env)


def test_event_time_reward_and_potential_telescoping():
    study = timed()
    study["ppo"]["gamma"] = 0.9
    study["reward"].update(double_bonus=80.0, residual_weight=25.0)
    p = SimpleNamespace(K=3, width=6.0, height=9.0, radii=(0.3, 0.4, 1.0))
    m = dict(
        first=2,
        second=3,
        result_id=None,
        input_type=2,
        result_type=None,
        points=60,
        tick=101,
    )
    n = m | dict(
        first=4, second=5, tick=113, input_type=0, result_id=6, result_type=1, points=2
    )
    info = dict(total_physics_ticks=125, physics_ticks=25, merge_events=[m, m, n])
    empty = dict(objects=np.empty((0, 7)), object_mask=np.zeros(0, bool))
    x = components(info, 62, p, study, before=empty, after=empty)
    assert x["removals"] == 1 and x["duration"] == 2.5
    assert x["reward"] == pytest.approx(
        140 * 0.9**0.1 + 2 * 0.9**1.3 + 25 * (0.9**2.5 - 1)
    )
    assert x["potential"] <= 0
    final = components(info, 62, p, study, before=empty, terminal=True)
    assert x["potential"] + 0.9**2.5 * final["potential"] == pytest.approx(-25)
    with pytest.raises(ValueError):
        components(info, 124, p, study)
    with pytest.raises(ValueError):
        components(info | dict(physics_ticks=3), 62, p, study)


@pytest.mark.parametrize("g,l", [(0.8, 0.96), (1.0, 1.0), (1e-8, 0.1), (0.999, 0.0)])
def test_variable_duration_gae(g, l):
    def inputs(device):
        real = lambda x: torch.tensor(x, device=device, dtype=torch.float32)
        flag = lambda x: torch.tensor(x, device=device, dtype=torch.bool)
        return gae(
            real([[5.0, 5.0], [3.0, 3.0], [12.0, 12.0]]),
            real([[2.0, 2.0], [1.0, 1.0], [8.0, 8.0]]),
            real([[1.0, 1.0], [8.0, 7.0], [30.0, 30.0]]),
            flag([[0, 0], [0, 0], [1, 0]]),
            flag([[0, 0], [0, 1], [0, 0]]),
            flag([[1, 1], [1, 1], [1, 1]]),
            gamma=g,
            lam=l,
            duration=real([[0.5, 0.5], [1.5, 1.5], [1.0, 1.0]]),
        )

    last = 12 - 8
    mid = 3 + g**1.5 * 8 - 1 + (g * l) ** 1.5 * last
    cut = 3 + g**1.5 * 7 - 1
    expected = [
        [
            3 + math.sqrt(g) + math.sqrt(g * l) * mid,
            3 + math.sqrt(g) + math.sqrt(g * l) * cut,
        ],
        [mid, cut],
        [last, 4 + g * 30],
    ]
    a, t = inputs("cpu")
    torch.testing.assert_close(a, torch.tensor(expected))
    if os.environ.get("SUIKA_STUDY_DEVICE") == "mps":
        assert torch.backends.mps.is_available()
        torch.mps.set_per_process_memory_fraction(0.4)
        m, n = inputs("mps")
        torch.testing.assert_close(m.cpu(), a, rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(n.cpu(), t, rtol=3e-5, atol=3e-5)


def test_aux_labels_before_and_after_removal_and_censoring():
    b = lambda x: np.asarray(x, bool)[:, None]
    raw = dict(
        terminated=b([0, 0, 0, 1, 0, 0]),
        truncated=b([0, 0, 0, 0, 0, 1]),
        valid=b([1] * 6),
        removals=b([0, 1, 0, 0, 0, 0]),
        is_drop=b([1, 1, 0, 1, 1, 1]),
        policy_version=np.zeros((6, 1)),
        episode_id=b([0, 0, 0, 0, 1, 1]),
    )
    labels, ok = delayed_labels(raw, 2)
    assert ok[:, 0, 0].tolist() == [True, True, True, True, False, False]
    assert labels[:, 0, 0].tolist() == [1, 1, 0, 0, 0, 0]
    assert labels[:, 0, 1].tolist() == [1, 0, 0, 0, 1, 0]
    assert ok[:, 0, 1].tolist() == [True, True, True, True, True, False]
    raw["policy_version"][0] = 1
    with pytest.raises(ValueError):
        delayed_labels(raw, 2)
