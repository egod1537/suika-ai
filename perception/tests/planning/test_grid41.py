import copy

import numpy as np
import pytest

from planning.grid41.collect import validate_row
from planning.grid41.design import (
    BINS,
    CLASSIC,
    NEAREST,
    PROFILE,
    allocation,
    grid,
    plan,
    read,
    world,
)


def test_grid_is_the_only_rule_change_and_assignment_is_disjoint():
    assert read(PROFILE) == read(CLASSIC) | {"action_bins": 41}
    cfg = plan()
    seeds = allocation()
    assert {k: len(v) for k, v in seeds.items()} == cfg["panels"]
    assert len(set().union(*seeds.values())) == 560
    assert len(set(NEAREST)) == BINS
    assert NEAREST[0] == 0 and NEAREST[-1] == 511
    np.testing.assert_array_equal(NEAREST, np.floor(np.linspace(0, 511, 41) + 0.5))


def test_actual_endpoints_and_matching_token_sequence():
    pytest.importorskip("merge_sim")
    w, p = world()
    old, _ = world(512)
    assert p.actions == 41
    diff = grid(old, 512)[list(NEAREST)] - grid(w)
    assert np.abs(diff).max() <= 5.16 / 511 / 2 + 0.000001
    for sim in (w, old):
        sim.reset(8311)
    for i in range(5):
        assert np.array_equal(w.observe()["global"][:10], old.observe()["global"][:10])
        w.step_classic_interval(drop_bin=i * 8, hold_ticks=28)
        old.step_classic_interval(drop_bin=NEAREST[i * 8], hold_ticks=28)


def test_tied_first_scores_and_bounded_lookahead():
    r = {
        "calls": [41, 20, 30, 100],
        "a": 0,
        "two": 2,
        "one": [10, 10, 8] + [-1e6] * 38,
        "deep": [[0, 40, 7, 7], [2, 8, 8, 4]],
        "current": 1,
        "next": 3,
        "predicted_points": 1,
        "predicted_end": False,
    }
    validate_row(r, 4)
    for update in (
        {"a": 2},
        {"two": 0},
        {"calls": [41, 20, 30, 110]},
        {"deep": [[1, 40, 7, 7], [2, 8, 8, 4]]},
        {"calls": [41, 10, 15, 50]},
        {"current": 6},
    ):
        with pytest.raises(ValueError):
            validate_row(r | update, 4)
    other = copy.deepcopy(r)
    other["one"] = [-1e6] * 41
    other.update(deep=[], calls=[41, 0, 0, 0], predicted_end=True, two=0)
    validate_row(other, 4)


def test_teacher_targets_never_use_unsearched_second_actions():
    from planning.grid41.dataset import targets

    r = {"one": [2.0] * 41, "two": 9, "a": 4, "deep": [[9, 31, 3, 1], [4, 8, 1, 3]]}
    y = targets(r)
    assert np.isfinite(y["q4"]).sum() == 2
    assert y["q2"][9] > y["q2"][4] and y["q4"][4] > y["q4"][9]
    with pytest.raises(ValueError, match="target"):
        targets(r | {"a": 11})
    z = targets(r | {"deep": []})
    assert np.all(z["q4"] == 2)


def test_model_only_takes_visible_fields_and_learns(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("merge_sim")
    from perception.data.schemas import digest
    from planning.grid41.actor import Ranker, Student, batch, load, resample
    from planning.grid41.dataset import FIT, features
    from planning.grid41.fit import train_epoch
    from planning.policy import WEB_VERSION, Actor, PolicySpec
    from planning.spatial.selected import desktop

    w, p = world()
    args = read(PROFILE)
    spec = PolicySpec(
        "grid41-fixture",
        "0" * 64,
        512,
        p.K,
        p.S,
        p.cap,
        p.width,
        p.height,
        p.velocity,
        p.radii,
        args["drop_epsilon"],
        p.hz,
        head="surface",
        version=WEB_VERSION,
        x_bounds=(w.action_position(0), w.action_position(40)),
        hold_ticks=16,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(100)
        parent = Actor(spec)
        initial = {k: t.clone() for k, t in parent.named_parameters()}
        old, _ = world(512)
        w.reset(132)
        obs = []
        for i in range(8):
            obs.append(w.observe())
            desktop(w, p, i * 4, 28)
        b = batch(obs)
        # Shared head evaluates the same physical locations the same way.
        base = parent(b).detach()
        parent = resample(parent, grid(w))
        torch.testing.assert_close(
            base[:, [0, 511]], parent(b)[:, [0, 40]], atol=2e-6, rtol=2e-5
        )
        with pytest.raises(ValueError):
            resample(parent, grid(old, 512))
        model = Student(parent, Ranker()).eval()
        altered = copy.deepcopy(obs)
        for q in altered:
            q["global"][-3] = 0.73
            q["global"][-1] = 33.0
            q["danger_timer"] = 21.0
            q["future"] = 2
            for key in ("objects", "object_mask"):
                q[key] = q[key][::-1].copy()
        z = model(b)
        assert z.shape == (8, 41)
        torch.testing.assert_close(model(batch(altered)), z, atol=2e-5, rtol=1.0e-4)
        f = features({i: parent for i in range(3)}, obs)
        assert f.shape == (8, 41, 53)
        data = {
            "x": torch.tensor(f),
            "one": torch.randn(8, 41),
            "a4": torch.arange(8),
            "q4": torch.randn(8, 41),
        }
        update = torch.optim.AdamW(model.ranker.parameters(), lr=0.001)
        loss = train_epoch(model.ranker, update, data, 4, 1, read(FIT), torch.arange(8))
        assert np.isfinite(loss) and not torch.equal(z, model(b))
        for key, t in parent.named_parameters():
            assert torch.equal(t, initial[key]) and t.grad is None
        out = tmp_path / "export.pt"
        torch.save(model.payload({"trial": "unit"}), out)
        exported, meta = load(out, digest(out))
        assert meta == {"trial": "unit"}
        torch.testing.assert_close(model(b), exported(b))
        assert exported.action(obs[0]) in range(41)
        with pytest.raises(ValueError, match="changed"):
            load(out, "a" * 64)


def test_training_loader_rejects_test_partition(tmp_path):
    from planning.grid41.dataset import block, dataset

    with pytest.raises(ValueError, match="partition"):
        dataset(tmp_path, "test")
    with pytest.raises(ValueError, match="test games"):
        block(tmp_path, "test", 0, 1, None, "")
