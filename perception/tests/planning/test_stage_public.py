"""Recompute stage counts with the final drop separated from live boundaries."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.spatial.stage_archive import REGISTRY
from planning.spatial.stage_public import check_rows
from planning.spatial.stages import LIMITS

OUT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def inspect(name, expected):
    path = OUT / f"stages-{name}.csv"
    doc = json.loads((OUT / f"stages-{name}.json").read_bytes())
    assert digest(path) == doc["rows_sha256"]
    plan = json.loads(REGISTRY.read_bytes())[name]
    assert digest_obj(plan) == doc["archive"]
    rows = defaultdict(list)
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            assert (
                int(r["live_mass"])
                <= int(r["first_cycle_mass"])
                <= int(r["total_mass"])
            )
            assert int(r["live_through"]) <= int(r["drops"])
            rows[r["group"]].append(r)
    assert set(rows) == set(expected) == set(doc["groups"])
    for group, block in rows.items():
        summary = doc["groups"][group]
        assert len(block) == summary["games"] == expected[group]
        assert len({r["seed"] for r in block}) == summary["seeds"]
        assert sum(int(r["births"]) > 0 for r in block) == summary["birth_games"]
        assert sum(int(r["clears"]) > 0 for r in block) == summary["clear_games"]
        assert max(int(r["live_mass"]) for r in block) == summary["max_live_mass"]
        for name, cutoff in LIMITS.items():
            state = summary["stages"][name]
            assert state["through_last"] == sum(
                int(r["first_cycle_mass"]) >= cutoff for r in block
            )
            assert state["eligible"] == sum(
                int(r["live_mass"]) >= cutoff for r in block
            )
            assert state["held"] == sum(bool(r[name + "_held"]) for r in block)
    refs = Counter(
        r["artifact"] for key, block in rows.items() if key != "enriched" for r in block
    )
    assert refs == {r["id"]: r["n"] for r in plan["refs"]}


def test_archived_stage_histories_are_separate_from_selected_training_peaks():
    inspect("history", {"historical": 732})
    inspect(
        "pilot", {"s0": 72, "enriched": 77, "curve": 1600, "final": 320, "selected": 19}
    )
    inspect("core", {"curve": 6000, "final": 240, "selected": 24})


def test_no_selected_replay_can_pass_as_validation():
    ref = dict(
        id="a", job="j", config="c", mode="fixed_drop", hold=16, n=1, source="selected"
    )
    plan = dict(refs=[ref])
    q = dict(
        parent="j", config="c", artifact="a", group="final", mode="fixed_drop", hold=16
    )
    result = dict(stop_reason="completed", lookahead=0, episodes=1, groups={"final": 1})
    with pytest.raises(ValueError, match="group"):
        check_rows([q], plan, result)
    with pytest.raises(ValueError, match="incomplete"):
        check_rows([q], plan, dict(result, lookahead=1))
