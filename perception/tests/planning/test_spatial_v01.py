"""Spatial v0.1 acceptance fixtures, including world and sensing boundaries."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiment_runtime.profiles import RECIPES
from planning.intervals import components
from planning.learning import gae
from planning.policy import ActorCritic
from planning.rollout import Worlds, collect
from planning.search import Chance, Decision, Edge, backup
from planning.spatial.batch import extract
from planning.spatial.config import StrategyConfig, resolve_arm
from planning.spatial.evaluator import evaluate
from planning.spatial.futures import new_world, step
from planning.spatial.observation import SpatialObject, SpatialObservation, from_image
from planning.spatial.reward import delta, shape_rollout
from planning.spatial.search import candidates, greedy, mcts
from planning.study_policy import policy_for

RADII = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)


def board(*items, radii=RADII, **kw):
    return SpatialObservation(
        tuple(SpatialObject(i, k, x, y, radii[k]) for i, (k, x, y) in enumerate(items)),
        0,
        8,
        0,
        9,
        radii,
        **kw,
    )


def test_g01_g03_corner_height():
    low, mid, high = (
        evaluate(board((7, x, y))) for x, y in ((0.95, 0.95), (4, 0.95), (0.95, 3))
    )
    assert low.features["corner"] > mid.features["corner"]
    assert high.features["corner"] < low.features["corner"]
    assert high.features["safety"] <= low.features["safety"]


def test_g02_g14_reflection_permutation_and_ties():
    rng = np.random.default_rng(19)
    for _ in range(30):
        state = board(
            *[(int(rng.integers(8)), *rng.uniform(0.6, 7.4, 2)) for _ in range(18)],
            current_kind=0,
            next_kind=3,
        )
        a = evaluate(state)
        perm = tuple(state.objects[i] for i in rng.permutation(len(state.objects)))
        for obs in (
            replace(state, objects=perm),
            replace(state, objects=tuple(replace(o, x=8 - o.x) for o in perm)),
        ):
            other = evaluate(obs)
            assert other.features == pytest.approx(a.features, abs=1e-6)
            assert other.total == pytest.approx(a.total, abs=1e-6)
    tied = board((6, 1, 1), (6, 3, 1), (6, 5, 1), (6, 7, 1))
    assert (
        evaluate(tied).features
        == evaluate(replace(tied, objects=tied.objects[::-1])).features
    )


def test_g04_g05_g06_g07_pair_geometry():
    close = evaluate(board((0, 1, 2), (0, 1.6, 2)))
    far = evaluate(board((0, 1, 2), (0, 5, 2)))
    block = evaluate(board((0, 1, 2), (0, 5, 2), (4, 3, 2)))
    assert close.features["pair"] > far.features["pair"]
    assert block.pair_edges[0]["blockers"] == 1
    assert block.pair_edges[0]["path"] < far.pair_edges[0]["path"]
    vertical = evaluate(board((0, 1, 2), (0, 1, 2.6)))
    assert close.pair_edges[0]["alignment"] > vertical.pair_edges[0]["alignment"]
    for n in (3, 4):
        state = board(*[(0, i + 1, 1) for i in range(n)])
        greedy_eval = evaluate(state)
        selected = [
            v[k] for v in greedy_eval.pair_edges if v.get("matched") for k in ("i", "j")
        ]
        assert len(set(selected)) == len(selected) == 2 * (n // 2)
        exact = evaluate(state, StrategyConfig(pair_matching="exact"))
        assert exact.features["pair"] >= greedy_eval.features["pair"] - 1e-9


def test_g08_ladder_is_directed_by_type():
    row = [(0, 1, 2), (1, 1.61, 2), (2, 2.42, 2), (3, 3.43, 2)]
    a = evaluate(board(*row))
    b = evaluate(board(*row[:2], (5, 2.42, 2), row[3]))
    assert a.features["ladder"] > b.features["ladder"] and len(a.ladder_path) == 4


def test_g09_g10_open_and_trap():
    visible = evaluate(board((0, 4, 2)))
    side = board((0, 4, 2), (5, 2.95, 2), (5, 5.05, 2))
    closed = evaluate(board((0, 4, 2), (5, 2.95, 2), (5, 5.05, 2), (5, 4, 3.2)))
    assert closed.per_object[0]["lateral_trap"]
    assert closed.per_object[0]["open"] < visible.per_object[0]["open"]
    assert closed.per_object[0]["trapped"] > visible.per_object[0]["trapped"]
    for name in ("depth", "width"):
        assert closed.diagnostics[name] <= evaluate(side).diagnostics[name]


def test_g11_g12_danger_eligibility():
    obs = board((1, 4, 9.1))
    falling = replace(obs, objects=(replace(obs.objects[0], first_contact=False),))
    assert (
        evaluate(obs).features["safety"] == 0
        and evaluate(obs).diagnostics["exceed"] > 0
    )
    assert evaluate(falling).features["safety"] == 1
    assert not evaluate(falling).applicability["safety"]


@pytest.mark.parametrize("k", [6, 8])
def test_g13_capacity_and_validity(k):
    for n in (0, 1, 128):
        state = board(
            *[(i % k, 0.25 + (i % 16) * 0.5, 1 + (i // 16)) for i in range(n)],
            radii=RADII[:k],
        )
        out = evaluate(state)
        assert out.validity["valid"]
        assert all(0 <= v <= 1 for v in [out.total, *out.features.values()])
        if not n:
            assert (
                out.features["trap_avoid"] == 1 and not out.applicability["trap_avoid"]
            )
            assert out.features["open"] < 1


def test_g15_g16_camera_roundtrip_invalid_gt_and_estimates():
    state = board((1, 1, 1.2), (4, 4, 2))
    camera = [
        replace(o, x=20 + 100 * o.x, y=900 - 100 * o.y, radius=100 * o.radius)
        for o in state.objects
    ]
    ob = from_image(
        camera,
        image_floor=900,
        image_left=20,
        pixels_per_unit=100,
        board_left=0,
        board_right=8,
        floor_y=0,
        danger_y=9,
        radii=RADII,
    )
    assert evaluate(ob).features == pytest.approx(evaluate(state).features)
    for invalid in (
        {"radius": -1},
        {"x": float("nan")},
        {"object_id": 1},
        {"x": 9},
        {"kind": -1},
        {"vy": float("inf")},
    ):
        items = (replace(state.objects[0], **invalid), state.objects[1])
        with pytest.raises(ValueError):
            replace(state, objects=items)
        result = evaluate(replace(state, objects=items, estimated=True))
        assert result.validity["rejected"] == 1 and not result.validity["valid"]
    with pytest.raises(ValueError):
        replace(state, radii=RADII[::-1])


def test_r01_r02_discounted_roundtrip():
    assert delta(0.8, 0.8, False, 3.0, 1.0, 0.2) == 0.0
    gamma = 0.98
    durations = np.array([0.25, 3, 0.4])
    x = np.array([0.1, 0.2, 0.3, 0.1])
    d = delta(x[:-1], x[1:], False, durations, gamma, 0.2)
    assert (d * gamma ** np.r_[0, durations[:-1].cumsum()]).sum() == pytest.approx(
        0.2 * (gamma ** durations.sum() - 1) * x[0]
    )
    assert delta(0.8, 0.8, False, 3.0, gamma, 0.2) < 0


def test_r03_r04_auto_reset_keeps_final_not_reset():
    cfg = dict(
        study=deepcopy(RECIPES["nm-a00-long"]["options"]["study"]),
        gamma=0.99,
        reward_scale=48,
    )
    cfg["study"]["spatial"] = resolve_arm("b9")
    raw = dict(
        terminated=np.array([[True, False, False]]),
        truncated=np.array([[False, True, False]]),
        duration=np.ones((1, 3)),
        valid=np.ones((1, 3), bool),
        reward=np.array([[15.0, 4.0, 6.0]]),
        potential=np.zeros((1, 3)),
    )

    def obs(x):
        return {"spatial_globals": np.repeat(np.asarray(x)[..., None], 6, axis=-1)}

    shape_rollout(
        raw,
        obs([[0.2, 0.2, 0.2]]),
        obs([0.9, 0.9, 0.1]),
        {(0, 0): obs(0.5), (0, 1): obs(0.6)},
        None,
        cfg,
    )
    assert raw["base_reward"].tolist() == [[15, 4, 6]]
    np.testing.assert_allclose(
        raw["shaping"][0], 0.2 * (0.99 * np.array([0, 0.6, 0.1]) - 0.2), atol=1e-7
    )
    np.testing.assert_allclose(
        raw["reward"], raw["base_reward"] + 48 * raw["shaping"], atol=1e-6
    )
    tensor = torch.as_tensor
    r = tensor(raw["reward"] / 48)
    _, target = gae(
        r,
        torch.zeros_like(r),
        torch.ones_like(r),
        tensor(raw["terminated"]),
        tensor(raw["truncated"]),
        tensor(raw["valid"]),
        gamma=0.99,
        lam=0.95,
    )
    np.testing.assert_allclose(target, r + tensor([[0, 0.99, 0.99]]), atol=1e-6)


def test_r05_double_once_without_termination():
    _, p = new_world()
    study = RECIPES["nm-a00-long"]["options"]["study"]
    event = dict(
        tick=18,
        points=66,
        first=2,
        second=3,
        input_type=p.K - 1,
        result_id=None,
        result_type=None,
    )
    info = dict(total_physics_ticks=20, physics_ticks=10, merge_events=[event, event])
    values = components(info, 66, p, study, terminal=False)
    assert values["reward"] == values["raw_score"] == 66 and values["removals"] == 1
    assert delta(0.2, 0.5, False, 1, 0.995, 0.2) > 0


def test_r06_monitor_unchanged_and_kernel_padding():
    torch.set_num_threads(1)
    study = deepcopy(RECIPES["nm-a00-long"]["options"]["study"])
    spec = policy_for(study)
    actor = ActorCritic(spec)

    def run(arm):
        if arm:
            study["spatial"] = resolve_arm(arm)
        torch.manual_seed(423)
        w = Worlds(2, 1, 41, spec=spec, study=study)
        cfg = dict(study=study, observable=True, **study["ppo"])
        data = collect(w, actor, 48, 0, cfg)
        return data, w.state(), torch.get_rng_state()

    base, state, rng = run(None)
    for arm in ("b1", "b7"):
        data, other, rng2 = run(arm)
        assert state["hashes"] == other["hashes"] and torch.equal(rng, rng2)
        for key in (
            "raw_score",
            "ticks",
            "actions",
            "removals",
            "cycle_id",
            "episode_id",
        ):
            np.testing.assert_array_equal(base.raw[key], data.raw[key])
        if arm == "b1":
            np.testing.assert_array_equal(base.raw["reward"], data.raw["reward"])
    _, p = new_world()
    batch = data.inputs
    batch["objects"][~batch["object_mask"]] = np.nan
    for settings in (
        StrategyConfig(),
        StrategyConfig(use_row=True, use_opposite_corner=True),
    ):
        expected = extract(batch, p, 7.979, settings, details=True, native=False)
        actual = extract(batch, p, 7.979, settings, details=True)
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6)
        assert not actual[1][~batch["object_mask"]].any()


def test_s01_s02_s03_search_budget_masks_and_immutable_root():
    n = Decision([], {})
    path = [(n, Edge(i, 0.5), Chance(0), r) for i, r in enumerate((1, 3))]
    assert backup(path, 4, 0.5) == pytest.approx(1 + 0.5 * (3 + 0.5 * 4))
    world, p = new_world()
    ob, _ = world.reset(113)
    ob, *_ = step(world, 230)
    ref = world.state_hash()
    before = world.clone("exact")
    a = greedy(world, p, 47)
    assert len(set(a["options"])) == 64 and a["calls"] == 64
    for enabled in (False, True):
        action, stats = mcts(world, p, 47, enabled, simulations=9, horizon=3)
        assert (
            stats["simulations"] == 9
            and stats["calls"] == 27
            and ob["action_mask"][action]
        )
    env = RECIPES["nm-t03-long"]["options"]["study"]["env"]
    mask = ob["action_mask"].copy()
    mask[:6] = False
    assert min(candidates({"action_mask": mask}, env)) >= 6
    assert max(candidates(ob, env, drops=0)) < 512
    assert max(candidates(ob, env, drops=1)) == 516
    assert (
        max(candidates(ob, env, drops=1, successive=env["max_consecutive_waits"])) < 512
    )
    assert ref == world.state_hash()
    for action in [41, 100]:
        step(world, action)
        step(before, action)
        assert world.state_hash() == before.state_hash()


def test_fixed_and_normalized_ablation_are_distinct():
    a = StrategyConfig.from_dict(resolve_arm("b10-fixed-pair")["config"])
    b = StrategyConfig.from_dict(resolve_arm("b10-norm-pair")["config"])
    assert sum(a.weights) == pytest.approx(0.75)
    assert sum(b.weights) == pytest.approx(1) and a.signature != b.signature
    with pytest.raises(ValueError):
        replace(a, weights=(1,) * 6)
