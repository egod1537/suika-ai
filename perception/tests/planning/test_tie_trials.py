"""The replication rule acts at a single assigned time using only the original beam."""

import pytest

from planning.spatial.tie_trials import PLAN, TURNS, N, decisions, read, verify
from planning.state import seed_for


def option(a, first, live, combined, next_action):
    return dict(
        action=a,
        first=first / 48,
        first_raw=first,
        terminal=False,
        live_replies=live,
        replies=12,
        value=combined,
        second=next_action,
    )


def options():
    return dict(
        first_candidates=16,
        calls=40,
        first_live=2,
        branches=[option(79, 20, 2, 1.0, 301), option(444, 20, 1, 2.0, 144)],
    )


def test_intervene_on_feasible_ties_only():
    beam = options()
    assert decisions(beam, 1) == dict(
        unchanged=[1], live=[79], tie=[444], next=[444], commit=[444, 144]
    )
    beam["branches"][1] = option(444, 19, 1, 2.0, 144)
    assert decisions(beam, 1) == dict(
        unchanged=[1], live=[79], tie=[79], next=[444], commit=[79]
    )
    beam["branches"][0]["live_replies"] = 0
    assert decisions(beam, 1)["commit"] == [444]
    assert decisions(beam, 1)["live"] == [444]
    beam["branches"][1]["live_replies"] = 0
    assert decisions(beam, 1)["tie"] == [79]


def test_include_losses_before_assigned_turn():
    outcome = dict(
        drops=1,
        actions=[34],
        tokens=[0],
        raw=[0] * 4,
        score=2,
        prior=2,
        final="x",
        alive20=0,
    )
    rec = dict(
        index=1, signature="a", seed=22, turn=40, root=None, arms={"unchanged": outcome}
    )
    assert not verify(rec, "a", 1, 22, 40)
    with pytest.raises(ValueError, match="assignment"):
        verify(rec, "a", 1, 22, 41)
    outcome["raw"][-1] = 1
    with pytest.raises(ValueError, match="terminal outcome"):
        verify(rec, "a", 1, 22, 40)


def test_prespecified_panel_is_balanced():
    cfg = read(PLAN)
    assert cfg["games"] == N == 2048
    assert tuple(cfg["turns"]) == TURNS == (40, 80, 120, 160)
    assert len({seed_for(cfg["seed_domain"], i) for i in range(N)}) == N
