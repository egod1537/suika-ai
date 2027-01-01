"""Published terminal stocks can be checked on either architecture."""

import csv
import json
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.spatial.replay_stock import Observe, aggregate
from planning.spatial.score_balance import GOAL, VALUE
from planning.spatial.selected import FIXTURE

DATA = Path(__file__).resolve().parents[3] / "docs/research/v01"


def read(k):
    return json.loads((DATA / (k + ".json")).read_bytes())


def rows(label):
    with (DATA / (label + ".csv")).open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def test_forward_same_event_objects_and_remember_true_parents():
    class Env:
        score = 55

        def step_classic_interval(self, **kw):
            assert kw == {"drop_bin": 8}
            return self.result

    env = Env()
    wrapped = Observe(env)
    for i, (a, b, c) in enumerate(((2, 1, 6), (4, 5, 7), (6, 7, 8), (8, 9, None)), 1):
        ev = {
            "first": a,
            "second": b,
            "result_id": c,
            "result_type": 9 if i < 3 else 10,
            "tick": i,
            "points": 45 if i < 3 else (55 if c else 66),
        }
        env.result = ({"turn": i, "merge_events": [ev], "total_physics_ticks": i},)
        assert wrapped.step_classic_interval(drop_bin=8) is env.result
    assert wrapped.score == env.score
    assert wrapped.events[2]["parents"] == ["1-1-2", "2-4-5"]
    assert wrapped.events[-1]["clear"]
    assert wrapped.ticks == 4


def test_stock_tables_and_freeze():
    files = sorted(DATA.glob("stock-*.json"))
    assert DATA / "stock-selected.json" in files
    for f in files:
        name = f.stem
        meta, records = read(name), rows(name)
        assert meta["rows_sha256"] == digest(f.with_suffix(".csv"))
        assert meta["credit_units"] == list(VALUE)
        assert meta["units_per_point"] == GOAL
        results = aggregate(records)
        assert results["arms"] == meta["arms"]
        assert results["summary"] == meta["summary"]
        assert results["conditional"] == meta["conditional"]
        with pytest.raises(ValueError):
            aggregate([records[0], records[0]])
        if name == "stock-study":
            expected = read("study")["stages_64"]["source"]
            assert meta["sources"] == expected
            assert len(records) == 1536 and len(meta["arms"]) == 12
            for label in meta["arms"]:
                group = [r for r in records if r["arm"] == label]
                assert [int(r["seed"]) for r in group] == list(range(1000, 1128))
            assert meta["summary"]["generated"] == 160
            assert meta["summary"]["held"] == 154
            assert not meta["summary"]["clears"]
        elif name == "stock-search":
            expected = {}
            for origin in ("one-step-games", "search-games"):
                assert meta["sources"][origin] == digest(DATA / (origin + ".json"))
                for r in rows(origin):
                    expected[r["arm"], r["seed"]] = r
            assert len(records) == len(expected) == 88
            for r in records:
                old = expected[r["arm"], r["seed"]]
                for field in (
                    "drops",
                    "score",
                    "ticks",
                    "total_mass",
                    "live_mass",
                    "W_held",
                ):
                    assert old[field] == r[field]
        else:
            assert name == "stock-selected" and len(records) == 1
            q = records[0]
            ref = json.loads(FIXTURE.read_bytes())
            assert int(q["drops"]) == ref["turns"]
            assert int(q["seed"]) == ref["seed"]
            assert int(q["score"]) == ref["score"]
            assert int(q["number_removed"]) == 1
            assert int(q["birth_tick"]) - int(q["newer_tick"]) == 1
