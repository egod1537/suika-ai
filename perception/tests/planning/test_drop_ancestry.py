import platform
import sys

import pytest

from planning.spatial.drop_ancestry import trace


def ball(i, k):
    return dict(id=i, type=k)


def merge(a, b, out, k, t):
    return dict(
        first=a,
        second=b,
        result_id=out,
        input_type=k,
        result_type=None if k == 10 else k + 1,
        tick=t,
        points=(k + 1) * (k + 2) // 2,
    )


def test_score_can_be_unrelated_to_this_drop():
    old = [ball(1, 1), ball(2, 1)]
    after = [ball(4, 2), ball(3, 0)]
    assert trace(old, after, 0, [merge(1, 2, 4, 1, 12)]) == ([], 0)


def test_partner_order_and_independent_points_in_one_interval():
    old = [ball(1, 1), ball(2, 2), ball(3, 0), ball(4, 0)]
    events = [merge(3, 4, 6, 0, 1), merge(5, 1, 7, 1, 1), merge(2, 7, 8, 2, 2)]
    post = [ball(6, 1), ball(8, 3)]
    assert trace(old, post, 1, events) == ([1, 2], 9)
    assert trace(old[::-1], post[::-1], 1, events) == ([1, 2], 9)
    with pytest.raises(ValueError, match="missing or extra"):
        trace(old, post[:1], 1, events)
    with pytest.raises(ValueError, match="exactly one"):
        trace(old, post + [ball(9, 0)], 1, events)
    with pytest.raises(ValueError, match="inconsistent"):
        trace(old, post, 1, [events[1], events[1], events[2], events[0]])
    with pytest.raises(ValueError, match="inconsistent"):
        trace(old, post, 1, [events[1], events[2], events[0]])


def test_new_drop_can_disappear_on_clear():
    old = [ball(1, 9), ball(2, 10)]
    assert trace(old, [], 9, [merge(1, 3, 4, 9, 1), merge(4, 2, None, 10, 2)]) == (
        [1, 2],
        121,
    )
    with pytest.raises(ValueError, match="highest pair"):
        trace(old, [], 9, [merge(1, 3, 4, 9, 1), merge(4, 2, 8, 10, 2)])


def test_selected_replay_preserves_every_turn_and_point():
    pytest.importorskip("merge_sim")
    from planning.spatial.selected import case
    from planning.spatial.stage_replay import replay

    env, p, q = case()
    game = {k: q[k] for k in ("seed", "actions", "score")}
    # Compare traced and untraced executions at each native build's endpoint.
    if sys.platform == "darwin" and platform.machine() == "arm64":
        game.update(actions=game["actions"][:149], score=1040, ticks=9202)
    elif sys.platform != "win32":
        pytest.skip("unmeasured build for the archived 64-position trajectory")
    out = replay(env, p, game, hold=28, save=False, trace_drops=True)
    audit = out["row"]["ancestry"]
    counts = audit["all"]
    assert counts["turns"] == len(game["actions"]) and counts["points"] == game["score"]
    assert out["row"]["gameover"]
    assert counts["scored"] == counts["merged"] + counts["other_only"]
    assert counts["own_points"] < counts["points"] and counts["other_only"] > 0
    assert (
        audit["skip_toward_higher"]["multi"]
        >= audit["skip_toward_higher"]["targeted_second"]
    )
    plain = replay(env, p, game, hold=28, save=False)
    del out["row"]["ancestry"]
    assert plain == out
