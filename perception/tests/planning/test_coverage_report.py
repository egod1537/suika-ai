"""Hold clocks and candidate sets must stay distinct in terminal reports."""

import csv
import json
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.spatial.coverage_report import (
    POOLS,
    WAITS,
    describe_grid,
    ranges,
    wall_rows,
)


def test_compact_ranges_keep_singletons_and_full_endpoints():
    assert ranges([]) == ""
    assert ranges([0, 1, 6, 8, 9, 10, 511]) == "0-1 6 8-10 511"
    assert ranges(range(512)) == "0-511"
    for bad in ([1, 1], [3, 2], [-1], [512]):
        with pytest.raises(ValueError):
            ranges(bad)


def test_each_held_grid_is_a_subset_of_the_preceding_grid():
    records = [
        dict(
            original=int(i == 3),
            seed=12,
            turn=170,
            current=3,
            preview=1,
            plain16=int(i < 16),
            reserve16=int(i < 16),
            uniform16=int(i < 16),
            live_0=1,
            live_16=int(i < 3),
            live_28=int(i == 2),
            live_55=0,
        )
        for i in range(512)
    ]
    observation = dict(
        index=1,
        action=3,
        seed=12,
        turn=170,
        speed=0.9,
        trials={str(k): dict(live=n) for k, n in ((0, 512), (16, 3), (28, 1), (55, 0))},
    )
    r = describe_grid(observation, records)
    assert [r["bins_" + k] for k in ("0", "16", "28", "55")] == [
        "0-511",
        "0-2",
        "2",
        "",
    ]
    records[2]["live_28"] = 0
    records[4]["live_28"] = 1
    with pytest.raises(ValueError):
        describe_grid(observation, records)


def test_no_replacement_is_distinct_from_observed_zero_gain():
    child = dict(
        first=23,
        gain=0,
        base=dict(live=0, score=None),
        wall=dict(live=0, score=None),
        target=None,
    )
    (row,) = wall_rows([dict(index=10, episode=23, children=[child])])
    assert row["gain"] == 0 and row["base_score"] is None
    assert row["new_action"] is None and row["old_raw"] is None


PUBLIC = Path(__file__).resolve().parents[3] / "docs/research/v01"


def read_csv(name):
    with (PUBLIC / (name + ".csv")).open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def expand(s):
    out = set()
    for token in s.split():
        k = token.split("-")
        out.update(range(int(k[0]), int(k[-1]) + 1))
    assert ranges(sorted(out)) == s
    return out


def test_grid_survival_counts_include_all_128_terminal_choices():
    doc = json.loads((PUBLIC / "terminal-512.json").read_bytes())
    assert digest(PUBLIC / "terminal-512.csv") == doc["rows_sha256"]
    assert digest(PUBLIC / "margins-terminal.json") == doc["margins_sha256"]
    data = read_csv("terminal-512")
    assert len(data) == len({r["seed"] for r in data}) == 128
    assert {int(q["index"]) for q in data} == set(range(128))
    for row in data:
        candidates = {k: expand(row[k + "_bins"]) for k in POOLS}
        assert all(len(v) == 16 for v in candidates.values())
        before = set(range(512))
        for wait in WAITS:
            alive = expand(row[f"bins_{wait}"])
            assert alive <= before and len(alive) == int(row[f"live_{wait}"])
            assert all(
                len(v & alive) == int(row[f"{k}_{wait}"]) for k, v in candidates.items()
            )
            if wait == 16:
                assert int(row["action"]) not in alive
            before = alive


def test_held_out_discovery_and_moving_condition_counts():
    doc = json.loads((PUBLIC / "coverage.json").read_bytes())
    assert digest(PUBLIC / "moving-centers.csv") == doc["moving_sha256"]
    assert digest(PUBLIC / "wall-probes.csv") == doc["wall_sha256"]
    rows = read_csv("moving-centers")
    terminals = [r for r in rows if r["panel"] == "terminal"]
    assert len(terminals) == 128
    dev = [r for r in rows if r["panel"] == "dev"]
    sources = {int(r["index"]): r["episode"] for r in dev}
    assert len(sources) == 840 and len(set(sources.values())) == 210
    omitted = {sources[int(i)] for i in doc["wall"]["discovery"]}
    wall = read_csv("wall-probes")
    assert all(
        r["episode"] == sources[int(r["index"])] and r["episode"] not in omitted
        for r in wall
    )
    selected = [r for r in wall if r["reason"] == "swap"]
    info = doc["wall"]["summary"]
    assert len(wall) == info["considered"] and len(selected) == info["changed"]
    for k, source in [("new", "replacement"), ("old", "discarded")]:
        assert sum(int(r[k + "_raw"]) for r in selected) == info[source]["all_points"]
