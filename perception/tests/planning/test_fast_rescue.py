"""Timing ledger checks for selected short-hold replays."""

import json
from pathlib import Path

import pytest

from planning.spatial.fast_rescue import WAITS, match, summarize


def example(b, stop, gain):
    row = dict(bin=b)
    for t in WAITS:
        row[f"live_{t}"] = int(stop > t)
        row[f"score_{t}"] = 105 + (gain if t > 28 else 0)
        row[f"top_{t}"] = int(gain > 0 and t > 28)
    return row


def test_extra_hold_can_gain_score_or_lose_life():
    rows = [example(0, 30, 0), example(1, 56, 100), example(2, 5, 0)]
    inputs = dict(
        sets={"12": {"base": [1, 2], "4": [0, 2]}},
        target=None,
        centers={"0": 1, "4": 0},
    )
    s = summarize(rows, inputs, 3)
    assert s["late_gain"] == s["waiting_loss"] == 1
    assert s["stages"]["28"]["best_count"] == 2
    assert s["stages"]["28"]["all_top"] == []
    last = s["stages"]["55"]
    assert last["best_live"] == 205 and last["live_top"] == [1]
    assert last["found"] == {"base": [1], "4": []}
    assert last["centered"] == {"0": True, "4": False}
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows[:-1], inputs, 3)


def test_saved_gain_is_relative_to_before_both_moves():
    row = example(1, 56, 100)
    ref = {
        "b": 1,
        **{f"live_{t}": 1 for t in WAITS},
        **{f"points_{t}": 5 + (100 if t == 55 else 0) for t in WAITS},
    }
    match(row, ref, 100)
    with pytest.raises(ValueError, match="different"):
        match(row, ref, 105)
    with pytest.raises(ValueError, match="different"):
        match(row, dict(ref, live_28=0), 100)


def test_release_is_one_tick_from_loss_and_two_neighbors_fail():
    path = Path(__file__).resolve().parents[3] / "docs/research/v01/fast-rescue.json"
    d = json.loads(path.read_bytes())
    assert d["matched"] == 320
    by_seed = {r["seed"]: r for r in d["examples"]}
    a = by_seed[1049]
    assert a["idle_loss_tick"] == 1 and a["release_score"] == 1786
    instant = a["stages"]["0"]
    assert instant["grids"]["64"]["stages"]["55"]["live"] == [18]
    assert instant["grids"]["512"]["stages"]["55"]["live_top"] == [146, 147, 148]
    left, center, right = instant["examples"]
    assert left["ticks"] == right["ticks"] == 3
    assert left["events"][0] == center["events"][0] == right["events"][0]
    assert center["score_28"] == 1806 and center["score_55"] == 1906
    assert [m["tick"] for m in center["events"]] == [1, 12, 37, 38]
    for seed in (1015, 1019):
        q = by_seed[seed]
        assert q["idle_loss_tick"] == 18
        for g in ("64", "512"):
            assert q["stages"]["0"]["grids"][g]["stages"]["55"]["live"]
            assert not q["stages"]["16"]["grids"][g]["stages"]["55"]["live"]
