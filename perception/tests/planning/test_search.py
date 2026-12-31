import numpy as np
import pytest

from planning.parallel import split
from planning.search import (
    Chance,
    Decision,
    Edge,
    Options,
    backup,
    choose,
    merge,
    policy,
    search,
)
from planning.state import Profile, environment, same


def test_returns_and_weighting():
    d1 = Decision([0], {0: 1.0})
    d2 = Decision([0], {0: 1.0})
    a, b = Edge(0, 1.0), Edge(0, 1.0)
    c, f = Chance(0), Chance(1)
    assert backup([(d1, a, c, 4), (d2, b, f, 6)], 11) == 21
    assert a.q == 21 and b.q == 17
    # Four equiprobable outcomes of value 0,0,0,20 have expectation 5.
    a = Edge(0, 1.0)
    for v in (0, 0, 0, 20):
        backup([(d1, a, c, 0)], v)
    assert a.q == 5 and a.square == 400
    r = dict(visits=[1], total=[20], square=[400], outcomes=[{"1": 1}], prior=[1])
    s = dict(visits=[3], total=[0], square=[0], outcomes=[{"0": 3}], prior=[1])
    row = merge([r, s])
    assert row["total"][0] / row["visits"][0] == 5
    assert row["outcomes"][0] == {"1": 1, "0": 3}
    assert split(10, 3) == [(0, 4), (4, 3), (7, 3)]
    assert choose({"visits": [4, 4, 0]}) == 0
    assert np.allclose(policy([0, 1, 3]), [0, 0.25, 0.75])
    with pytest.raises(ValueError):
        policy([0, 0])


def test_toy_chance_optimum():
    # a0 yields 2. a1 yields 10 with p=.4 and 0 otherwise. Exact optimum a1.
    d = Decision([0, 1], {0: 0.5, 1: 0.5})
    opts = Options(c=15)
    rng = np.random.default_rng(2027)
    for i in range(10000):
        e = d.select(opts)
        outcome = int(rng.random() < 0.4)
        ch = e.outcomes.setdefault(outcome, Chance(outcome))
        backup([(d, e, ch, 2 if e.action == 0 else 10 * outcome)], 0)
    assert d.edges[1].q == pytest.approx(4, abs=0.25)
    assert d.edges[1].n > d.edges[0].n and d.n == 10000


def test_world_stochastic():
    pytest.importorskip("merge_sim")
    env = environment()
    p = Profile.of(env)
    before, _ = env.reset(801)
    state = env.state_hash()
    opt = Options(simulations=18, horizon=2, width=6)
    r = search(env, p, opt, 33)
    assert sum(r["visits"]) == 18 and r["completed"] == 18
    assert all(sum(d.values()) == v for v, d in zip(r["visits"], r["outcomes"]))
    assert state == env.state_hash() and same(env.observe(), before)
    env.reseed_future(9999)
    other = search(env, p, opt, 33)
    assert other["visits"] == r["visits"] and other["total"] == r["total"]
    assert search(env, p, opt, 1, deadline=0.0)["completed"] == 0
    assert search(env, p, Options(tick_limit=1), 1)["completed"] == 0
    env.begin_decision(choose(r))
    with pytest.raises(ValueError):
        search(env, p, opt, 33)
