"""The 512-way actor uses only the camera contract and public coordinates."""

import numpy as np
import torch

from planning.policy import Actor, distribution, pack, tensor_inputs
from planning.rollout import Worlds, spec_for


def test_web_head_is_full_resolution_permutation_invariant_and_public():
    spec = spec_for("surface")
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

    import pytest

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
