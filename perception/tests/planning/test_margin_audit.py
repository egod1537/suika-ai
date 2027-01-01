"""Margins require a viable alternative. A later frame cannot choose the action."""

import base64
import json
from pathlib import Path

import pytest

from planning.spatial.margin_audit import check_log, contrast, select


def grid():
    return [
        dict(trial_action=i, points_16=1, live_16=0, plain16=int(i % 32 == 0))
        for i in range(512)
    ]


def test_keep_sole_survivor_when_adjacent_bins_lose():
    g = grid()
    assert select(g, "plain16", 1) == (None, None, 0)
    g[32]["live_16"] = 1
    assert select(g, "plain16", 1) == (32, 32, 2)
    g[32]["live_55"] = 0
    g[0]["live_55"] = 1
    assert select(g, "plain16", 1) == (32, 32, 2)


def test_resolution_boundary_and_no_extra_call_for_other_anchor():
    g = grid()
    for i in (0, 1, 32, 24, 40):
        g[i]["live_16"] = 1
    g[32]["points_16"] = 20
    assert select(g, "plain16", 1) == (32, 0, 3)
    assert select(g, "plain16", 8) == (32, 32, 2)
    with pytest.raises(ValueError):
        select(g, "plain16", 0)
    with pytest.raises(ValueError):
        select(g[:64], "plain16", 8)


def test_flags_must_match_recorded_actions_and_cost():
    q = dict(
        a=0,
        b=3,
        proposal=6,
        next_proposal=9,
        next_ok=1,
        turn=1,
        outcomes=[1, 0, 5, 9, 1, 1, 0, 2],
    )
    item = dict(seed=1, flags=[q], score=30, codes="42")
    source = dict(
        score="30",
        turns="2",
        actions_b64=base64.b64encode(bytes([0, 22])),
        mistakes="0",
    )
    rows, cost = check_log(item, source)
    assert cost == 3 and contrast(rows)["two_live"]["gains"] == 1
    with pytest.raises(ValueError, match="invalid neighbor"):
        check_log(dict(item, codes="12"), source)
    with pytest.raises(ValueError, match="impossible paired"):
        check_log(
            dict(item, flags=[dict(q, outcomes=[1, 0, 5, 9, 0, 1, 0, 2])]), source
        )


def test_released_changes_are_counterfactual_only():
    path = Path(__file__).resolve().parents[3] / "docs/research/v01/margins-base.json"
    d = json.loads(path.read_bytes())
    assert (
        d["turns"] == 27663 and d["triggered"] == 108 and d["rerank"]["changed"] == 81
    )
    assert d["no_next"]["one_live"]["losses"] == 1
    assert d["gated"]["changed"] == 70 and d["gated"]["one_live"]["losses"] == 0
    assert (
        d["gated"]["two_live"]["gains"] == 14 and d["gated"]["two_live"]["losses"] == 0
    )
    assert contrast([r for r in d["rows"] if r["next_ok"]]) == d["gated"]
