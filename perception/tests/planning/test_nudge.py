"""VX02 requires distinct original partners and a distant control on every board."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiment_runtime.contracts import digest_obj
from planning.spatial.nudge import PLAN, SIDES, locate, summary, verify
from planning.spatial.nudge_bench import analyze

XS = np.linspace(0.444, 5.604, 512)
RADII = [0.23, 0.3, 0.42, 0.48, 0.6, 0.79, 0.9, 1.1, 1.25, 1.52, 1.78]
PAIR = [(2.1, 5, 4), (3.5, 5, 4)]
VEL = [(0.2, 0), (-0.1, 0)]
OUT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def scene(objects=PAIR, speed=VEL, incoming=0):
    return locate(np.arange(512), XS, incoming, objects, speed, RADII)


def test_target_and_impact_sides_depend_on_geometry_not_velocity():
    q = scene()
    assert q == scene(PAIR[::-1], VEL[::-1])
    assert q["gap"] == pytest.approx(0.2)
    assert q["closing"] == pytest.approx(0.3)
    assert q["actions"] == {"inner": 223, "center": 164, "outer": 105, "far": 511}
    assert q["relative_x"]["outer"] < 0 < q["relative_x"]["inner"]
    apart = scene(speed=VEL[::-1])
    assert apart == dict(q, closing=-q["closing"])
    assert scene(speed=[(0, 4), (0, -4)])["closing"] == 0


def test_gap_and_incoming_require_a_distinct_larger_pair():
    assert scene([], []) is None
    assert scene(incoming=4) is None
    assert scene([PAIR[0], (3.5, 5, 5)]) is None
    assert scene([PAIR[0], (3.2, 5, 4)]) is None
    assert scene([PAIR[0], (4.0, 5, 4)]) is None
    for speed in ([], [(0, 1), (float("nan"), 0)], [(0,), (1,)]):
        with pytest.raises(ValueError, match="public board"):
            scene(speed=speed)


def test_common_time_discards_late_pair_and_distinguishes_earlier_merge():
    item = json.loads((OUT / "vx02-rows.json").read_bytes())[0]
    for name, t in item["trials"].items():
        t.update(pair=1, remaining=0, competing=0, pair_tick=15, ticks=20)
    item["trials"]["outer"]["pair_tick"] = 16
    item["trials"]["center"]["ticks"] = 15
    verify(item, RADII, 512)
    stats = summary([item], True)
    assert stats["center_common"] == dict(
        both=0, same_tick=0, outer_only=0, control_only=1
    )
    assert stats["far_common"] == dict(
        both=1, same_tick=0, outer_only=0, control_only=0
    )
    for key, value in [
        ("action", 5000),
        ("competing", 1),
        ("pair_tick", 0),
        ("ticks", 14),
        ("remaining", 0.5),
        ("pair_tick", None),
        ("pair", 0),
    ]:
        invalid = deepcopy(item)
        invalid["trials"]["far"][key] = value
        with pytest.raises(ValueError):
            verify(invalid, RADII, 512)
    with pytest.raises(ValueError, match="unpaired"):
        analyze([item, item])


def test_vx02_release_recomputes_groups_edges_and_distant_control():
    plan = json.loads(PLAN.read_bytes())
    data = json.loads((OUT / "vx02.json").read_bytes())
    rows = json.loads((OUT / "vx02-rows.json").read_bytes())
    assert plan["scheduler_enabled"] is False and tuple(plan["positions"]) == SIDES
    assert plan["previous"] == "VX01" and plan["related"] == ["LD47"]
    assert data["plan"] == digest_obj(plan)
    previous = data["previous"]
    assert previous["all"]["n"] == 251
    assert [previous["all"]["total"][s]["pair"] for s in SIDES] == [63, 64, 70, 66]
    for item in previous["witnesses"].values():
        verify(item, RADII, 64)
    current = data["current"]
    assert len({q["board"] for q in rows}) == len(rows) == 114
    assert sorted([q["episode"] for q in rows] + current["excluded"]) == list(
        range(128)
    )
    for item in rows:
        verify(item, RADII, 512)
    for key, sample in analyze(rows).items():
        assert sample == current[key]
    assert current["approaching"]["n"] + current["other"]["n"] == len(rows)
    assert current["all"]["far_common"]["same_tick"] == 28
