import numpy as np
import pytest

from planning.spatial.density_diagnostic import (
    CLASSIC,
    GRID,
    choices,
    denser,
    experiment,
    offsets,
    report,
)
from planning.spatial.diagnostics import geometry


def select(pieces, k=1):
    return choices(
        np.linspace(0.444, 5.604, 512),
        k,
        geometry()["radii"],
        pieces,
        offsets(CLASSIC)[2],
    )


def test_bracket_preserves_anchors_and_needs_no_hidden_orientations():
    pieces = [(1.7285, 7.4657, 2), (1.4371, 6.8195, 1), (0.48, 6.7381, 3)]
    a = select(pieces)
    assert set(a["bracket"]) - set(a["reserve"]) == {60}
    assert a["bracket"][:8] == a["reserve"][:8]
    assert select(pieces[::-1]) == a
    a = select(pieces[1:])
    assert a["bracket"] == a["reserve"]


def test_density_empty_surface_and_budget():
    for k in range(5):
        sets = select([], k)
        assert all(len(set(v)) == 16 and set(v) <= set(GRID) for v in sets.values())
        assert sets["bracket"] == sets["reserve"]
        assert sets["uniform"] == np.linspace(0, 511, 16).round().astype(int).tolist()
    with pytest.raises(ValueError, match="anchor count"):
        denser(17, None, None, None)


def test_test_set_and_duplicates_rejected_before_simulation():
    with pytest.raises(ValueError, match="outside development"):
        experiment(dict(split="test"), None, {})
    with pytest.raises(ValueError, match="duplicate"):
        report([dict(index=1), dict(index=1)])


def test_all_terminal_and_zero_gain_have_distinct_denominators():
    from planning.spatial.density_diagnostic import TAGS

    def row(index, score):
        dead = dict(live=0, max_gain=None, positive=0)
        live = dict(live=1, max_gain=score, positive=int(score > 0))
        return dict(
            index=index,
            episode=index // 2,
            coverage={k: dict(roots=1) for k in TAGS},
            one={k: dead if k == "reserve" and index == 0 else live for k in TAGS},
            next_sweeps=0,
            changes=0,
            changed_union=0,
            calls=16,
            two=None,
        )

    data = report([row(0, 2), row(1, 0), row(2, 1)])
    d = data["summary"]["uniform"]["difference_from_reserve"]
    assert d["available"]["n"] == 3 and d["available"]["better"] == 1
    assert d["max_gain"]["n"] == 2 and d["max_gain"]["mean"] == 0
    assert d["max_gain"]["games"] == 2
