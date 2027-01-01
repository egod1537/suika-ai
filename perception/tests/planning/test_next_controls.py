"""Keep the first-action list constant when separating the two NEXT decisions."""

import copy

import pytest

from planning.spatial.next_controls import alternatives, variants
from planning.spatial.next_decomposition import (
    METRICS,
    PATHS,
    contrasts,
    public_rows,
    validate,
)


def branch(a, first, live, score):
    return dict(
        action=a,
        first=first,
        first_raw=10 * first,
        terminal=False,
        replies=12,
        live_replies=live,
        value=score,
    )


def beam():
    return dict(
        first_candidates=16,
        calls=52,
        first_live=3,
        branches=[branch(11, 2, 0, 100), branch(17, 1, 3, 4), branch(0, 1, 7, 8)],
    )


def test_replies_do_not_change_single_step_order():
    stats = beam()
    assert [q["action"] for q in alternatives(stats)] == [11, 17, 0]
    stats["branches"][0]["live_replies"] = 1
    assert [q["action"] for q in alternatives(stats)] == [11, 11, 11]
    for q in stats["branches"]:
        q.update(live_replies=0)
    stats["branches"][0]["value"] = 0
    assert [q["action"] for q in alternatives(stats)] == [11, 11, 0]
    stats["branches"][1]["first"] = 4
    with pytest.raises(ValueError):
        alternatives(stats)


def test_terminal_branch_keeps_the_same_action():
    q = dict(
        first_candidates=16,
        calls=16,
        first_live=0,
        branches=[branch(5, 0, 0, 0) | dict(replies=0, terminal=True)],
    )
    assert [b["action"] for b in alternatives(q)] == [5] * 3
    with pytest.raises(ValueError):
        alternatives(q | dict(calls=64))


def sample():
    ref = dict(
        actions=dict(g0_safe=143, g1_safe=144, next0=0, next1=0),
        calls=dict(next0=52, next1=52),
    )
    actions, calls, info = variants(ref, dict(next0=beam(), next1=beam()))
    values = {m: dict.fromkeys(METRICS, 0) for m in actions}
    r = dict(
        index=2,
        episode=323,
        phase="danger",
        actions=actions,
        calls=calls,
        values=values,
        choices=info,
    )
    p = {k: r[k] for k in ("index", "episode", "phase")}
    for k, a in actions.items():
        values[k]["score_20"] = a
        p[k + "_action"] = a
        p[k + "_calls"] = calls[k]
        p.update({f"{k}_{m}": v for m, v in values[k].items()})
    return r, p


def test_budget_and_replay_identity():
    row, p = sample()
    validate([row], [p])
    assert len(list(public_rows([row]))) == 8
    r = contrasts([row])
    for chain in PATHS:
        a, b, c, d = chain

        def delta(u, v):
            return r[v + "-" + u]["all"]["score_20"]["mean"]

        assert delta(a, b) + delta(b, c) + delta(c, d) == delta(a, d)
    with pytest.raises(ValueError, match="published"):
        validate([row], [p | dict(next0_action=11)])
    for key in ("one0", "next0"):
        bad = copy.deepcopy(row)
        bad["calls"][key] -= 1
        with pytest.raises(ValueError, match="budget"):
            validate([bad], [p])
    row["values"]["one0"]["score_20"] = 1000
    with pytest.raises(ValueError, match="same action"):
        validate([row], [p])
