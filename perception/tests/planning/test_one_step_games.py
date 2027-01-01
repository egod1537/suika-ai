"""The control has only one ply but retains the original order of actions and ties."""

import copy

import pytest

from planning.spatial.compare_search import matched
from planning.spatial.one_step_games import N, common
from planning.spatial.one_step_report import TRIPLES, paired_results


def example():
    info = [
        dict(action=a, first_raw=10, first=1.0, terminal=False) for a in (1, 2, 6, 8)
    ]
    control = dict(seed=2199, tokens=[1, 2, 0, 0], actions=[1, 2, 6, 8], stats=info)
    full = dict(
        seed=2199,
        tokens=[1, 2, 0],
        actions=[1, 2, 9],
        stats=[dict(branches=[dict(b)]) for b in info[:3]],
    )
    return control, full


def test_verify_prefix_up_to_and_including_first_decision_that_changed():
    c, d = example()
    assert common(c, d) == 3
    d["stats"][-1]["branches"][0]["first_raw"] = 11
    with pytest.raises(ValueError, match="different one-step"):
        common(c, d)
    c, d = example()
    d["tokens"][-1] = 2
    with pytest.raises(ValueError, match="prefix"):
        common(c, d)
    c, d = example()
    d["actions"][-1] = 6
    with pytest.raises(ValueError, match="identical"):
        common(c, d)


def test_match_the_same_seeds_including_all_four_arms_of_the_original_comparison():
    traces = {}
    history = dict(comparisons={})
    for mode, refs in enumerate(TRIPLES):
        for j, k in enumerate(refs):
            traces[k] = [
                dict(
                    episode=i,
                    seed=200 - i,
                    score=10 * mode + i + j**2,
                    drops=1,
                    ticks=64,
                    clears=0,
                    top=False,
                    terminal=True,
                    stats=[dict(elapsed_s=0.01)],
                    tokens=[i % 5],
                )
                for i in range(N)
            ]
        a, _, b = refs
        history["comparisons"][b + "-" + a] = matched(traces, a, b, N)
    results = paired_results(traces, history)
    assert len(results) == 6
    assert results["next1-one1"]["score"]["ci"] == [3, 3]
    changed = copy.deepcopy(traces)
    changed["g1_safe"][1]["score"] += 1
    with pytest.raises(ValueError, match="reference changed"):
        paired_results(changed, history)
    traces["one0"][1]["seed"] = 0
    with pytest.raises(ValueError, match="unmatched"):
        paired_results(traces, history)


def test_single_drop_follows_reference_beam_and_leaves_world_unchanged():
    pytest.importorskip("merge_sim")
    from planning.spatial.futures import new_world, step
    from planning.spatial.next_search import search_next
    from planning.spatial.one_step_games import decide

    env, p = new_world()
    env.reset(926)
    for k in (45, 78, 496, 135, 306):
        step(env, k)
    original = env.state_hash()
    for enabled in (True, False):
        q = decide(env, p, 174, enabled)
        _, s = search_next(env, p, 174, enabled=enabled)
        expected = s["branches"][0]
        assert all(
            q[k] == expected[k] for k in ("action", "first_raw", "first", "terminal")
        )
        assert q["calls"] == 16 and s["calls"] > q["calls"]
        assert env.state_hash() == original
