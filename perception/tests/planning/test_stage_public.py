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
        for target, cutoff in LIMITS.items():
            state = summary["stages"][target]
            assert state["through_last"] == sum(
                int(r["first_cycle_mass"]) >= cutoff for r in block
            )
            assert state["eligible"] == sum(
                int(r["live_mass"]) >= cutoff for r in block
            )
            assert state["held"] == sum(bool(r[target + "_held"]) for r in block)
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
    ref = {
        "id": "a",
        "job": "j",
        "config": "c",
        "mode": "fixed_drop",
        "hold": 16,
        "n": 1,
        "source": "selected",
    }
    plan = {"refs": [ref]}
    q = {
        "parent": "j",
        "config": "c",
        "artifact": "a",
        "group": "final",
        "mode": "fixed_drop",
        "hold": 16,
    }
    result = {
        "stop_reason": "completed",
        "lookahead": 0,
        "episodes": 1,
        "groups": {"final": 1},
    }
    with pytest.raises(ValueError, match="group"):
        check_rows([q], plan, result)
    with pytest.raises(ValueError, match="incomplete"):
        check_rows([q], plan, dict(result, lookahead=1))


@pytest.mark.parametrize(
    "batch",
    [k for k in ("core", "p4", "spatial") if (OUT / f"stages-{k}.csv").is_file()],
)
def test_replayed_fixed_validation_matches_training_rows(batch):
    with (OUT / f"stages-{batch}.csv").open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    if batch == "p4":
        inspect("p4", {"curve": 4800, "final": 240, "selected": 24})
    elif batch == "spatial":
        refs = json.loads(REGISTRY.read_bytes())[batch]["refs"]
        selected = sum(r["n"] for r in refs if r["source"] == "selected")
        curves = [r["n"] for r in refs if r["source"] == "curve"]
        final = len(curves) * 20
        inspect(
            batch, {"curve": sum(curves) - final, "final": final, "selected": selected}
        )
    cohort = {"p4": 4, "spatial": 3, "core": 3}[batch]
    models = json.loads((OUT / "training-runs.json").read_bytes())["models"]
    jobs = {
        m["job"]: m["design"]["end_epoch"]
        for m in models
        if m["design"]["stage"] == cohort
        and (m["design"]["arm"] in ("a", "b", "c", "d")) == (batch != "spatial")
    }
    assert jobs and set(jobs) == {q["parent"] for q in data}
    with (OUT / "training-fixed.csv").open(encoding="utf8", newline="") as f:
        rows = [q for q in csv.DictReader(f) if q["job_id"] in jobs]
    expected = {(q["job_id"], int(q["epoch"]), int(q["env_index"])): q for q in rows}
    assert len(expected) == len(rows)
    for r in data:
        if r["group"] == "selected":
            assert not r["policy"] and r["selection"]
            continue
        job, epoch = r["policy"].rsplit("-", 1)
        assert job == r["parent"]
        assert r["group"] == ("final" if int(epoch) == jobs[job] else "curve")
        q = expected.pop((job, int(epoch), int(r["episode"])))
        assert (q["score"], q["drops"], q["number_removed"]) == (
            r["score"],
            r["drops"],
            r["clears"],
        )
        assert (q["watermelon"] == "True") == bool(int(r["births"]))
        assert (q["termination_reason"] == "gameover") == (r["gameover"] == "True")
    assert not expected
