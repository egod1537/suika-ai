"""Static disk tests with no synthesized game labels."""

from types import SimpleNamespace

import pytest

from planning.spatial.diagnostics import geometry
from planning.spatial.floor_clearance import floor_fit, gap, measure, span, target


def profile():
    spec = geometry()
    return SimpleNamespace(
        radii=spec["radii"], width=spec["board_right"] - spec["board_left"]
    )


def test_width_bound_and_nonadjacent_obstacle():
    p = profile()
    assert span([1.78, 0.9, 0.48]) == pytest.approx(6.10593691118)
    assert span([1.78, 0.9, 0.6]) == pytest.approx(6.38109661884)
    assert span([1.78, 0.42, 1.25]) - p.width == pytest.approx(0.0004149803163)
    assert span([1, 0.02, 1]) == pytest.approx(4)
    with pytest.raises(ValueError):
        span([])


@pytest.mark.parametrize(
    ("lower", "n", "clearance"), [(10, 6, 1.819979487), (9, 4, 1.299979487)]
)
def test_reflected_disk_constraints(lower, n, clearance):
    p = profile()
    for left in (True, False):
        disks = target(p.width, p.radii, lower, left)
        assert max(y + r for x, y, r in disks) == pytest.approx(4.859979487)
        assert disks[1][1] - disks[1][2] == pytest.approx(clearance)
        assert gap(*disks[0], [disks[1]]) == pytest.approx(0)
        assert [
            k for k, r in enumerate(p.radii[:9]) if floor_fit(p.width, r, disks)
        ] == list(range(n + 1))


def test_below_is_not_intrusion_and_negative_excess_is_visible():
    p = profile()

    def ball(i, kind, x, y):
        return dict(id=i, k=kind, r=p.radii[kind], x=x, y=y)

    scene = [
        ball(1, 10, 1.78, 1.78),
        ball(2, 9, 4.1, 3.1),
        ball(3, 0, 4.0, 0.25),
        ball(4, 0, 5.85, 3.3),
    ]
    row = measure(scene, p)
    assert row["top_excess"] < 0
    assert row["below"] == row["nonintruding"] == row["outside_intruders"] == 1
    assert not row["below_depth"] and row["all_depth"] > 0
    reflected = measure([q | dict(x=p.width - q["x"]) for q in scene], p)
    assert reflected["all_depth"] == pytest.approx(row["all_depth"])
    assert reflected["lower_side"] != row["lower_side"]
