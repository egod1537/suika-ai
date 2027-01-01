"""Keep root actions public, account for all calls and score matched continuations."""

from copy import deepcopy

import numpy as np
import pytest

from planning.spatial.boundary import refine
from planning.spatial.compare_next import verify_choice
from planning.spatial.futures import new_world, step
from planning.spatial.interval_bench import check
from planning.spatial.interval_proposals import (
    complete,
    coverage,
    intervals,
    reserve_proposals,
    surface,
)
from planning.spatial.next_search import proposals, search_next, select
from planning.state import same


def test_rays_distinguish_object_from_type_and_skip_floor():
    ids, k = surface(
        [0.0, 1.0, 2.0, 3.0],
        0,
        [0.1, 0.4],
        [(1.0, 1.0, 1), (2.0, 1.0, 1), (2.0, 2.0, 0)],
    )
    assert list(ids) == [-1, 0, 2, -1]
    assert list(k) == [-1, 1, 0, -1]
    assert intervals(np.array([0, 1, 2, 4, 5, 6]), np.array([1, 1, 2, 2, -1, 1])) == [
        (0, 2),
        (2, 3),
        (3, 4),
        (5, 6),
    ]
    assert coverage(np.arange(4), ids, k, 0, [1, 3])["miss_same"] == 1
    assert coverage(np.arange(4), ids, k, 0, [1, 2])["missed"] == 0
    empty = surface([0, 1], 1, [0.1, 0.4], [])
    assert intervals(np.arange(2), empty[0]) == []


def test_anchors_first_then_same_next_and_narrow_intervals():
    legal = np.arange(64)
    xs = legal / 64
    types = np.full(64, -1, dtype=int)
    ids = types.copy()
    for i, (a, b, k) in enumerate(
        [(2, 4, 3), (6, 7, 1), (11, 13, 2), (16, 17, 4), (20, 24, 1), (30, 31, 0)]
    ):
        types[a:b] = k
        ids[a:b] = i
    picks, n = complete(legal, xs, [], 1, [0.1] * 5, (ids, types), 4)
    assert n == 4 and len(set(picks)) == 16
    assert picks[:8] == [0, 9, 18, 27, 36, 45, 54, 63]
    assert picks[8:12] == [6, 21, 11, 16]
    assert coverage(legal, ids, types, 1, picks)["miss_same"] == 0


def test_public_proposal_has_no_lookahead_and_preserves_sparse_masks():
    env, p = new_world()
    env.reset(66)
    for a in (32, 32, 130, 420):
        ob = step(env, a)[0]
    modified = deepcopy(ob)
    modified["global"][p.S : 2 * p.S] = 0
    modified["objects"][:, 2:4] = 1
    values = reserve_proposals(env, ob, p, 43)
    assert len(set(values)) == 16 and values == reserve_proposals(env, modified, p, 43)
    assert proposals(env, ob, p, 16, 43) == reserve_proposals(env, ob, p, 43, reserve=0)
    modified["action_mask"][:] = False
    modified["action_mask"][[4, 18, 449]] = True
    assert sorted(reserve_proposals(env, modified, p, 43)) == [4, 18, 449]
    with pytest.raises(ValueError):
        reserve_proposals(env, ob, p, 43, reserve=5)


def test_refinement_reproduces_next_and_shares_only_identical_moves():
    env, p = new_world()
    env.reset(1001)
    ob = step(env, 72)[0]
    state = env.state_hash()
    preview = int(ob["global"][p.S : 2 * p.S].argmax())
    a, base = search_next(env, p, 51)
    verify_choice(base, a, preview)
    with pytest.raises(ValueError):
        verify_choice(dict(base, calls=70), a, preview)
    shared = {}
    b, q = refine(env, p, 51, local=False, mode="position", shared=shared)
    check("next1", q, b, dict(next=preview))
    assert (
        a == b
        and q["ticks"] == base["ticks"]
        and q["second"] == select(base["branches"])["second"]
    )
    assert q["calls"] == len(shared) == 64 and not q["reused"]
    c, paired = refine(
        env, p, 51, mode="projected", reserve=4, contact=True, shared=shared
    )
    check("combined", paired, c, dict(next=preview))
    assert paired["reused"] >= 8 and paired["calls"] <= 64
    plain, r = refine(env, p, 51, mode="projected", reserve=4, contact=True)
    assert r["probes"] == paired["probes"] and plain == c
    assert same(env.observe(), ob) and env.state_hash() == state
    _, repeat = refine(env, p, 52, local=False, mode="position", shared=shared)
    assert not repeat["reused"]
    _, next_hold = refine(
        env, p, 51, hold=28, local=False, mode="position", shared=shared
    )
    assert not next_hold["reused"]
    with pytest.raises(ValueError):
        refine(env, p, 51, contact=True, local=False)
    env.reseed_future(12345)
    _, unseen = refine(env, p, 51, mode="projected", reserve=4, contact=True)
    assert unseen["probes"] == paired["probes"]
