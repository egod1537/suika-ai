"""Recompute every selected timing example from its public turn records."""

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.spatial.replay_material import KINDS, ledger, summarize, to_clear
from planning.spatial.stages import LIMITS

PUBLIC = Path(__file__).resolve().parents[3] / "docs/research/v01"


def test_goal_uses_one_existing_watermelon_and_counts_removal():
    assert to_clear([0] * 10 + [2]) == 1
    assert to_clear([0] * 9 + [2, 1]) == 2
    assert to_clear([0] * 9 + [1, 1]) is None
    assert to_clear([0] * 9 + [4, 0]) is None
    assert to_clear([3, 2, 2, 1, 3, 2, 0, 1, 1, 1, 1]) == 11
    with pytest.raises(ValueError, match="insufficient"):
        ledger("sample", [0, 1], {2: [0]})
    with pytest.raises(ValueError, match="outside"):
        ledger("sample", [0, 0], {3: [0]})


def rows(name):
    path = PUBLIC / name
    report = json.loads((PUBLIC / "case-stock.json").read_bytes())
    assert digest(path) == report["files"][name]
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f)), report["cases"]


def test_all_four_first_cycle_ledgers_and_terminal_summaries():
    games, reports = rows("case-stock.csv")
    assert set(reports) == {q["kind"] for q in games} == set(KINDS)
    for label in KINDS:
        game = [r for r in games if r["kind"] == label]
        fruit = [int(r["token"]) for r in game]
        events = {
            int(r["turn"]): list(map(int, r["inputs_merged"].split())) for r in game
        }
        reconstructed = ledger(label, fruit, events)
        for row, source in zip(reconstructed, game, strict=True):
            assert {k: "" if v is None else str(v) for k, v in row.items()} == source
        summary = summarize(reconstructed)
        assert summary == {k: reports[label][k] for k in summary}
    assert reports["grid"]["at_least_2048"] == [[330, 2055, 11]]
    assert reports["selected"]["at_least_2048"][-1] == [371, 2068, 3]
    assert reports["selected"]["first_clear"] == 372


def test_distinguish_losing_drop_from_a_real_action_after_crossing():
    data, reports = rows("grid-material.csv")
    assert Counter((int(r["seed"]), int(r["bins"]), int(r["depth"])) for r in data) == {
        (s, b, d): 1
        for s in range(730000, 730128)
        for b in (41, 512)
        for d in (1, 2, 3)
    }
    for r in data:
        total, before = int(r["total_mass"]), int(r["live_mass"])
        assert total - before in {1, 2, 4, 8, 16}
        for key in ("W", "WM", "WW"):
            turn = int(r[key + "_drop"] or 0)
            assert bool(turn) == (total >= LIMITS[key])
            assert 0 <= turn <= int(r["drops"])
            assert (0 < turn < int(r["drops"])) == (before >= LIMITS[key])
    assert [int(r["seed"]) for r in data if int(r["live_mass"]) >= 2048] == [730061]
    assert sum(int(r["total_mass"]) >= 2048 for r in data) == 2
    high = max(data, key=lambda q: int(q["score"]))
    assert reports["grid"]["points"] == int(high["score"])
    assert reports["grid"]["max_live_mass"] == int(high["live_mass"])
