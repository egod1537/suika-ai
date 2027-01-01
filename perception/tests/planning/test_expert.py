import time

import numpy as np
import pytest

from planning.expert import Batcher, observation_key
from planning.search import Options, search
from planning.state import Profile, environment, same


def test_bounded_versioned_inference():
    pytest.importorskip("merge_sim")
    env = environment()
    p = Profile.of(env)
    first, _ = env.reset(701)
    other, *_ = env.step(4)
    assert observation_key(first, "a") != observation_key(first, "b")
    calls = []

    def compute(items):
        calls.append(len(items))
        return [(x["action_mask"].astype(float) / p.actions, 7.0) for x in items]

    ident = ("job", "profile", "model-version")
    server = Batcher(compute, p, ident, capacity=1)
    t = time.monotonic()

    def ask(ob, num, identity=ident, deadline=t + 5.0):
        return identity, num, t, deadline, ob

    results = server.process(
        [ask(first, 1), ask(first, 2), ask(other, 3), ask(other, 4, deadline=t - 1)]
    )
    assert [a[1] for a in results] == [1, 2, 3, 4] and results[3][2] is None
    assert len(server.cache) == 1
    assert server.process([ask(other, 5)])[0][2][1] == 7.0
    assert calls == [2] and server.stats["hits"] == 2 and server.stats["expired"] == 1
    with pytest.raises(ValueError):
        server.process([ask(first, 1, ("stale",))])
    with pytest.raises(ValueError):
        server.process([ask(first | dict(hidden_rng=5), 1)])


@pytest.mark.parametrize("prior,value", [(True, False), (False, True), (True, True)])
def test_informed_tree_budget(prior, value):
    pytest.importorskip("merge_sim")
    env = environment()
    p = Profile.of(env)
    public, _ = env.reset(17)
    h = env.state_hash()
    options = Options(prior=prior, value=value, horizon=2, simulations=16, width=8)
    with pytest.raises(ValueError):
        search(env, p, options, 123)

    def infer(ob, _):
        return np.arange(1, p.actions + 1, dtype=float), 400.0

    root = search(env, p, options, 123, infer=infer)
    assert sum(root["visits"]) == root["completed"] == 16
    assert np.count_nonzero(root["visits"]) == 8
    assert np.isclose(np.sum(root["prior"]), 1.0)
    assert env.state_hash() == h and same(public, env.observe())
