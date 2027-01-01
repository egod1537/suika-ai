from types import SimpleNamespace

import numpy as np
import pytest

from planning.spatial.moving_centers import center, choices, target
from planning.spatial.terminal_pairs import REPLIES, classify
from planning.spatial.terminal_rank import confusion, decision, rank


def alternative(a, expanded=False, original=False):
    return dict(
        trial_action=a,
        live_28=1,
        expanded=expanded,
        original=original,
        reserve16=0,
        predicted_value=float(a),
        points_28=5,
        predicted_points=6,
        predicted_live=True,
    )


def attempt(a, n, b):
    return dict(
        trial_action=a, second_trials=n, live_second=b, two_points=-1 if b < 0 else 8
    )


def test_priority_first_witness_and_exhaustion():
    assert REPLIES[:7] == [0, 11, 21, 32, 42, 53, 63]
    assert sorted(REPLIES) == list(range(64))
    rows = [alternative(62), alternative(0, True, True), alternative(1, False, True)]
    log = [attempt(i, 64, -1) for i in (0, 1, 62)]
    assert classify([], [])["result"] == "no_first"
    assert classify(rows, log) == dict(
        result="no_second", first_live=3, second_trials=192
    )
    assert classify(rows, [attempt(0, 3, 21)])["known_searched_pair"]
    assert not classify(rows, [attempt(0, 8, REPLIES[7])])["known_searched_pair"]
    assert classify(rows, log[:1] + [attempt(1, 2, 11)])["result"] == "unexpanded"
    assert classify(rows, log[:2] + [attempt(62, 1, 0)])["result"] == "missing"
    with pytest.raises(ValueError, match="priority"):
        classify(rows, [attempt(62, 1, 0)])
    with pytest.raises(ValueError, match="unchecked"):
        classify(rows, log[:-1])
    with pytest.raises(ValueError, match="partial"):
        classify(rows, [attempt(0, 63, -1)])
    with pytest.raises(ValueError, match="invalid witness"):
        classify(rows, [attempt(0, 2, 0)])


def test_rank_reproduction_and_missed_death_denominators():
    leaves = {k: (1, 30, 20) for k in REPLIES[:7]}
    q = alternative(8, True, True)
    row = rank(q, leaves)
    leaves[0] = (0, -999980, 20)
    loss = rank(q | dict(trial_action=9, live_28=0, predicted_value=10), leaves)
    result, ratio = decision({8: row, 9: loss}, 9)
    assert result["leaf"] == 11 and result["value"] == pytest.approx(
        0.15 * 10 + 0.85 * 30
    )
    assert ratio["first"] == 8 and ratio["fraction"] == 1
    with pytest.raises(ValueError, match="observed loss"):
        decision({8: row, 9: loss}, 8)
    del leaves[0]
    with pytest.raises(ValueError, match="unavailable"):
        rank(q, leaves)
    d = confusion(1000, 10, 4, 3)
    assert d["accuracy"] == 0.996
    assert d["missed_fraction"] == 0.3
    assert d["death_recall"] == 0.7
    assert d["death_given_predicted_live"] == pytest.approx(3 / 992)
    with pytest.raises(ValueError):
        confusion(1000, 10, 2, 3)


def strawberry(vx):
    p = SimpleNamespace(
        S=5,
        radii=(0.23, 0.30, 0.42, 0.48, 0.60),
        hz=50,
        width=6.208,
        height=8.979,
        velocity=10,
    )
    obs = dict(
        objects=np.array(
            [
                [4.045 / p.width, 7.19 / p.height, vx / 10, 2.31 / 10, 0, 1, 0, 0, 0],
                [0.3, 0.9, 0.4, 0.4, 1, 0, 0, 0, 0],
            ]
        ),
        object_mask=np.ones(2, dtype=bool),
    )
    obs["global"] = np.array([0, 1, 0, 0, 0, 0, 1, 0, 0, 0])
    return obs, p


@pytest.mark.parametrize("width", [12, 16])
def test_visible_projection_does_not_use_contact_time_or_future(width):
    ob, p = strawberry(-1.977)
    xs = np.linspace(0.444, 5.604, 64)
    assert [center(target(ob, p), xs, p.hz, t) for t in (0, 4, 8)] == [44, 42, 40]
    picks = choices(ob, p, xs, width)
    assert 40 in picks["base"] and set(picks["base"]) == set(picks["8"])
    assert 42 in picks["4"] and 44 in picks["4"]
    ob["global"][5:] = 0
    assert picks == choices(ob, p, xs, width)
    with pytest.raises(ValueError):
        center(target(ob, p), xs, p.hz, 7)
    no_move, p = strawberry(-0.49)
    assert target(no_move, p) is None
    pools = choices(no_move, p, xs, width)
    assert pools["4"] == pools["8"] == pools["base"]


@pytest.mark.parametrize("width", [12, 16])
def test_512_proposal_guards_and_spend(width):
    xs = np.linspace(0.444, 5.604, 512)
    ob, p = strawberry(-2.4)
    arms = choices(ob, p, xs, width)
    for lag in (4, 8):
        q = arms[str(lag)]
        assert len(q) == len(set(q)) == width
        assert center(target(ob, p), xs, p.hz, 0) in q
        assert center(target(ob, p), xs, p.hz, lag) in q
        assert q[: width // 2] == arms["base"][: width // 2]
        assert len(set(q) - set(arms["base"])) <= 1
