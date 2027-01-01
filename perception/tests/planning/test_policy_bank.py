"""Tests for saved-board probes without live training state."""

from copy import deepcopy

import numpy as np
import pytest

from planning.long_horizon.policy_bank import HORIZONS, METRICS, STREAMS, label, verify
from planning.long_horizon.policy_comparison import (
    LABELS,
    bootstrap,
    contrast,
    summaries,
)


def sample():
    return dict(
        root=dict(action=50, entropy=0.2, probability=0.8, edge=1, left=1, center=0),
        samples=[
            dict(
                stream=i,
                actions=[50, 90, 10],
                tokens=[0, 1, i % 5],
                outcomes=[
                    dict(
                        {k: 0 for k in METRICS},
                        drops=3,
                        censored=False,
                        horizon=h,
                        score=i,
                        own_gain=i,
                    )
                    for h in HORIZONS
                ],
            )
            for i in range(STREAMS)
        ],
    )


def test_paired_streams_check_individual_actions_and_episode_identity():
    board = dict(split="val", current=0, next=1)
    a, b = sample(), sample()
    verify(board, [a, b])
    assert len(summaries(a)) == len(LABELS)
    assert summaries(a)[LABELS.index("score_20")] == 3.5
    b["samples"][0]["tokens"][-1] = 4
    with pytest.raises(ValueError, match="prefix"):
        verify(board, [a, b])
    with pytest.raises(ValueError, match="development"):
        verify(board | dict(split="test"), [sample()])
    b = deepcopy(a)
    b["samples"][1]["outcomes"][0]["own_gain"] = 4
    with pytest.raises(ValueError, match="incomplete"):
        verify(board, [b])
    with pytest.raises(ValueError):
        label("pilot", 101041)
    assert label("a3", 101041) == "a3-101041"


def test_cluster_draw_keeps_all_observations_of_an_episode_together():
    x = np.array([[[-10.0], [10.0], [-20.0], [20.0]]])
    s = bootstrap([1, 1, 2, 2], x, draws=2000)
    assert s["games"] == 2 and s["roots"] == 4 and s["replicates"] == 1
    assert np.allclose(s["ci"], [[0, 0]])
    # Dependence across policy replicates on the same board is also preserved.
    y = np.vstack([x - 10, x + 10])
    s = bootstrap([1, 1, 2, 2], y, draws=2000)
    assert np.allclose(s["ci"], [[-10, 10]])
    assert np.allclose(s["mean"], 0)
    with pytest.raises(ValueError):
        bootstrap([1, 1], x)


def test_action_agreement_and_position_distance_are_measured_per_pair():
    rows = [dict(index=i, phase="late", episode_seed=i // 2) for i in range(4)]
    a = np.tile(summaries(sample()), (2, 4, 1)).astype(float)
    b = a.copy()
    b[:, :, LABELS.index("score_20")] += 12
    xa = np.zeros((2, 4), int)
    xb = np.array([[0, 100, 0, 0], [0, 0, 200, 0]])
    out = contrast(rows, a, b, xa, xb, draws=100)
    assert out["effects"]["score_20"]["ci"] == [12, 12]
    assert out["effects"]["agreement"]["mean"] == 0.75
    assert out["effects"]["distance_bins"]["mean"] == 37.5
    assert out["by_phase"]["late"]["n"] == 4
    assert out["examples"][1]["delta"] == 12


def test_online_action_matches_ordinary_policy_path():
    torch = pytest.importorskip("torch")
    pytest.importorskip("merge_sim")
    from experiment_runtime.profiles import RECIPES
    from planning.long_horizon.policy_bank import first
    from planning.policy import Actor
    from planning.spatial.futures import actor_move, new_world
    from planning.study_policy import policy_for

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        net = Actor(policy_for(RECIPES["nm-lh-c"]["options"]["study"])).eval()
    env, _ = new_world()
    ob, _ = env.reset(58)
    state = env.state_hash()
    result = first(net, ob)
    assert result["action"] == actor_move(net, ob)
    assert 0 <= result["entropy"] <= 1.000001
    assert env.state_hash() == state


def test_private_parent_copy_is_actor_only_and_requires_verified_input(
    tmp_path, monkeypatch
):
    from dataclasses import asdict

    torch = pytest.importorskip("torch")
    from experiment_runtime.profiles import RECIPES
    from perception.data.schemas import digest
    from planning.long_horizon import parent_actor as source
    from planning.policy import ActorCritic
    from planning.study_policy import policy_for

    net = ActorCritic(policy_for(RECIPES["nm-lh-c"]["options"]["study"]))
    job = "j" + "e" * 16
    original = tmp_path / "runs" / job / "latest.pt"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"private fixture")
    pin = dict(job=job, sha256=digest(original))
    state = dict(
        identity=dict(seed=41, spec=asdict(net.spec)),
        epoch=488,
        model=net.state_dict(),
        optimizer="private",
    )
    monkeypatch.setattr(source, "ROOT", tmp_path)
    monkeypatch.setattr(source, "registered", lambda *_: (pin, source.model_hash(net)))
    monkeypatch.setattr(source, "load_run", lambda _: state)
    name, sha = source.issue(41)
    assert source.issue(41) == (name, sha)
    saved = torch.load(
        tmp_path / "strategy-exports" / name, map_location="cpu", weights_only=True
    )
    assert set(saved) == {"format", "model", "spec"}
    assert not any(s.startswith(("critic.", "auxiliary.")) for s in saved["model"])
    original.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        source.issue(41)
