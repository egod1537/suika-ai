from types import SimpleNamespace

import pytest

from planning.spatial.large_routes import History, bounds, inward, pair, report_scene
from planning.spatial.moving_audit import effects, result
from planning.spatial.selected import PROFILE
from planning.spatial.stage_replay import read


def p():
    cfg = read(PROFILE)
    return SimpleNamespace(
        width=cfg["board_width"], radii=[q["radius"] for q in cfg["tokens"]]
    )


def obj(i, k, x, y, u=0, v=0):
    return dict(id=i, type=k, x=x, y=y, angle=0, vx=u, vy=v)


def test_geometric_limits_are_symmetric_not_a_clear_label():
    b = bounds(p(), 7.979)
    assert b["pineapple_and_watermelon_slack"] == pytest.approx(0.148)
    assert b["vertical_margin"] == pytest.approx(1.379)
    assert b["watermelon_min_dy"] == pytest.approx(2.379431865)
    assert b["melon_inward"] == pytest.approx(0.128)
    assert b["melon_inward_dy1"] == inward(6.208, 1.52, -1)
    assert inward(6.208, 1.52, -1) == pytest.approx(0.2971813014)
    assert inward(6.208, 1.52, 3.041) is None
    assert inward(6.208, 1.78, 1) == 0
    with pytest.raises(ValueError):
        inward(1, 2, 1)


def test_closing_velocity_and_intervening_disk_removal():
    spec = p()
    # Synthetic geometry only. Collider paths for a lower fruit are bookkeeping.
    a, b, c = (
        obj(1, 9, 1.52, 1.52, 0.1),
        obj(2, 9, 4.688, 1.52, -0.3),
        obj(3, 0, 3.104, 1.52),
    )
    scene = dict(objects=[a, b, c], total_ticks=1)
    _, active, _ = report_scene(scene, spec)
    q = active[9, 1, 2]
    assert q["gap"] == pytest.approx(0.128)
    assert q["closing"] == pytest.approx(0.4)
    assert q["between"] == [3]
    h = History()
    h.capture(scene, spec, 1)
    h.capture(dict(objects=[b, a], total_ticks=2), spec, 1)
    h.merges([dict(first=1, second=2, tick=3, input_type=9)])
    data = h.finish()
    track = data["pairs"][0]
    assert track["observations"] == track["approaching"] == 2
    assert track["blocker_consumed"] == track["cleared_segment"] == 1
    assert data["events"][0]["tracked"]
    assert pair(a | dict(r=1.52), a | dict(r=1.52), [])["closing"] is None
    with pytest.raises(ValueError, match="nonconsecutive"):
        h.capture(dict(objects=[b], total_ticks=4), spec, 2)


def test_layout_uses_actual_centers_and_no_handedness():
    spec = p()
    balls = [
        obj(4, 10, 4.4, 4.82),
        obj(2, 9, 4.5, 1.52),
        obj(7, 8, 1.25, 1.25),
        obj(8, 8, 1.25, 4.15),
    ]
    for mirror in (False, True):
        scene = [q | dict(x=spec.width - q["x"] if mirror else q["x"]) for q in balls]
        states, _, _ = report_scene(dict(objects=scene), spec)
        assert states[0]["watermelon_above"]
        assert states[0]["reverse_layout"] and states[0]["opposite_pineapples"] == 2
        states, _, _ = report_scene(dict(objects=scene[:-1]), spec)
        assert not states[0]["reverse_layout"]


def test_moving_trials_do_not_average_terminal_bin_as_score_zero():
    masks = {"base": [0, 1], "4": [0, 2], "8": [0, 3]}
    base = {0: None, 1: 0}
    sample = result(masks, base, {2: None, 3: 5}.__getitem__)
    assert sample["extra_calls"] == 2
    q = [(123, sample | dict(target=(1, 1, 1, 1, 1)))]
    a = effects(q, "4")
    b = effects(q, "8")
    assert a["lost"] == 1 and a["effect_both"] is None
    assert b["both"] == 1 and b["effect_both"]["mean"] == 5
    with pytest.raises(ValueError, match="baseline"):
        result(masks, {0: None}, lambda b: None)
