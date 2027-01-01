"""The 512-way actor uses only the camera contract and public coordinates."""

import numpy as np
import pytest
import torch

from planning.policy import Actor, distribution, pack, tensor_inputs
from planning.rollout import Worlds, spec_for


@pytest.mark.parametrize("head", ["surface", "neighbors"])
def test_web_head_is_full_resolution_permutation_invariant_and_public(head):
    spec = spec_for(head)
    assert spec.actions == 512 and spec.hold_ticks == 16
    assert len({round(960 + 108 * (spec.x(0, a) - 3.104)) for a in range(512)}) == 512
    assert spec.x(0, 1) == spec.x(4, 1)
    actor = Actor(spec).eval()
    batch = Worlds(4, 2, 114, spec=spec)
    blank = tensor_inputs(pack(batch.obs, observable=True))
    assert torch.isfinite(actor(blank)).all()
    for a in ([0, 110, 355, 511], [511, 450, 256, 0], [257, 14, 188, 300]):
        batch.advance(np.array(a))
    x = tensor_inputs(pack(batch.obs, observable=True))
    with torch.no_grad():
        a = actor(x)
        for k in ("objects", "object_mask", "feature_valid", "confidence"):
            x[k] = x[k].flip(1)
        x["globals"][:, -3] = float("nan")
        second = actor(x)
    assert a.shape == (4, 512)
    torch.testing.assert_close(a, second, rtol=1e-5, atol=1e-6)
    x["action_mask"][:, :510] = False
    p = distribution(a, x["action_mask"])[0]
    assert not p[:, :510].any()
    assert (p[:, 510:] > 0).all()
    state = batch.state()
    other = Worlds(4, 3, 114, state, spec=spec)
    for world in [batch, other]:
        world.advance(np.array([450, 511, 257, 256]))
    assert batch.state() == other.state()


def test_web_camera_and_guide_are_distinct_from_flat_or_off_center_views():
    from dataclasses import replace

    from perception.data.provider_web import web_profile
    from perception.inference.web_panel import empty, guide
    from planning.proposal import compatible, decoder, screen_x

    p = web_profile()
    spec = spec_for("surface")
    compatible(p, spec)
    assert decoder(spec)["world_x_bounds"] == list(spec.x_bounds)
    assert len({round(screen_x(p, spec.x(0, a))) for a in range(512)}) == 512
    for wrong in (replace(spec, x_bounds=(0.1, 5.4)), spec_for("flat")):
        with pytest.raises(ValueError):
            compatible(p, wrong)
    state = np.full((64, 192, 3), 210, np.uint8)
    assert not guide(state)
    state[33:37, 94:98] = 255
    assert guide(state)
    assert not guide(np.roll(state, 10, axis=1))
    assert not guide(np.full_like(state, 255))
    board = np.zeros((384, 256, 3), np.uint8)
    assert not empty(board)
    board[:] = (246, 229, 175)
    assert empty(board)
    board[-23:-9, 10:20] = 0
    assert not empty(board)


def test_partial_guide_visible_through_the_pile():
    from perception.inference.web_panel import visible_line

    rgb = np.full((1080, 1920, 3), 205, np.uint8)
    assert not visible_line(rgb)
    # A narrow glint and an off-center line do not unlock an action.
    rgb[211:217, 957:963] = 255
    rgb[463:499, 984:992] = 255
    assert not visible_line(rgb)
    rgb[211:230, 957:963] = 255
    assert visible_line(rgb)
    rgb[200:250, 957:963] = 0
    rgb[460:471, 957:963] = 255
    rgb[701:719, 957:963] = 255
    assert visible_line(rgb)
    rgb[:] = 255
    assert not visible_line(rgb)


def test_top_fruit_count_survives_rollout_boundary_and_only_counts_valid_finishes(
    monkeypatch,
):
    spec = spec_for("surface")
    worlds = Worlds(1, 1, 845, spec=spec)
    action = np.array([10])

    def simulate(top, terminal=False, error=False):
        count = len(worlds.history[0]) + 1
        info = dict(
            error=error,
            score=0,
            turn=count,
            merge_events=[{"result_type": spec.types - 1}] * top,
            reset_seed=901,
            final_observation={"action_mask": np.zeros(spec.actions, bool)},
        )
        monkeypatch.setattr(
            worlds,
            "step",
            lambda _: (
                worlds.obs,
                np.array([0]),
                np.array([terminal]),
                np.array([False]),
                [info],
            ),
        )
        return worlds.advance(action)[-1]

    assert simulate(2) == []
    assert worlds.state()["reached_top"] == [True]
    assert simulate(1, terminal=True) == [(0, 2, True)]
    assert worlds.state()["reached_top"] == [False]
    assert simulate(0, terminal=True) == [(0, 1, False)]
    assert simulate(1, terminal=True, error=True) == []
    assert worlds.state()["reached_top"] == [False]


def test_unfinished_high_tier_game_keeps_its_counter_on_restore():
    spec = spec_for("surface")
    a = Worlds(1, 1, 913, spec=spec)
    a.advance(np.array([90]))
    a.reached_top[0] = True
    before = a.state()
    b = Worlds(1, 1, 913, before, spec=spec)
    assert b.state() == before
    assert "reached_top" not in pack(b.obs, observable=True)


def test_neighbor_queries_describe_visible_higher_tiers_only():
    spec = spec_for("neighbors")
    actor = Actor(spec).eval()
    base = Actor(spec_for("surface")).eval()
    worlds = Worlds(1, 1, 817, spec=spec)
    data = tensor_inputs(pack(worlds.obs, observable=True), trim=False)
    x = data["objects"]
    x.zero_()
    data["globals"].zero_()
    data["globals"][0, 0] = 1
    r = spec.radii
    a = 210
    center = spec.x(0, a)
    for i, pos in enumerate(
        [center, center + r[0] + r[1], center + r[0] + 2 * r[1] + r[2]]
    ):
        x[0, i, 0] = pos / spec.width
        x[0, i, 1] = 2 / spec.height
        x[0, i, 4 + i] = 1
        data["object_mask"][0, i] = True
        data["feature_valid"][0, i] = True
        data["confidence"][0, i] = 1
    f = actor.surface_features(data)
    assert f.shape == (1, 512, 32)
    torch.testing.assert_close(f[:, :, :17], base.surface_features(data))
    assert f[0, a, 17] > 0.99 and f[0, a, 18] > 0.99
    # An occluded fruit cannot complete the visible path, even if the
    # detector left stale values behind in an unused slot.
    data["object_mask"][0, 2] = False
    x[0, 2, :] = float("nan")
    data["confidence"][0, 2] = float("nan")
    changed = actor.surface_features(data)
    assert changed[0, a, 17] > 0.99 and changed[0, a, 18] == 0
    assert torch.isfinite(actor(data)).all()
    data["feature_valid"][0, 1, 0] = False
    assert actor.surface_features(data)[0, a, 17] == 0


def test_neighbors_do_not_cross_the_walls_or_relabel_an_old_checkpoint():
    from dataclasses import replace

    spec = spec_for("neighbors")
    with pytest.raises(ValueError):
        replace(spec_for("flat"), head="neighbors")
    with pytest.raises(ValueError):
        replace(spec, head="query")
    with pytest.raises(RuntimeError):
        Actor(spec).load_state_dict(Actor(spec_for("surface")).state_dict())
    actor = Actor(spec)
    world = Worlds(1, 1, 922, spec=spec)
    x = tensor_inputs(pack(world.obs, observable=True))
    x["objects"].zero_()
    x["objects"][0, 0, 0] = spec.x(0, 0) / spec.width
    x["objects"][0, 0, 1] = 0.39
    x["objects"][0, 0, 4] = 1
    x["object_mask"][0, 0] = True
    x["feature_valid"][0, 0] = True
    f = actor.surface_features(x)
    assert f[0, 0, 5] > 0 and not f[0, -1, 5:].any()
