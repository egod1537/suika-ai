"""Keep both choices separate and verify the three previously measured cells."""

import csv
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.spatial.bridge_components import CELLS, ORIGINAL, check, statistics

OUT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def fixture():
    rows = []
    for i, cell in enumerate(CELLS):
        first, second = cell.split("_")
        rows.append(
            dict(
                episode=1,
                seed=4433,
                root="original",
                turn=41,
                cell=cell,
                direction=-1,
                mid=250,
                offset=10,
                initial=200,
                score=213,
                drops=44,
                strict=0,
                first_points=0,
                points=10,
                later_points=3,
                watermelon=0,
                clear=0,
                survived=1,
                placement={"toward": 240, "outside": 260, "ppo": 340}[first],
                reply=250 if second == "center" else 253,
                ticks=2200,
                final=str(i),
            )
        )
    return rows


def test_crossed_choices_leave_first_action_fixed_and_keep_first_losses():
    rows = fixture()
    assert set(check(rows)) == set(CELLS)
    for q in rows[:2]:
        q.update(
            drops=41,
            score=204,
            points=4,
            first_points=4,
            later_points=0,
            reply=None,
            survived=0,
            final="a",
        )
    assert check(rows)["toward_center"]["survived"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        statistics([check(rows), check(rows)])


def test_changed_first_action_or_continuation_cannot_change_only_one_cell():
    original = fixture()
    for k, v in (
        ("seed", 0),
        ("strict", 2),
        ("placement", 320),
        ("reply", 253),
        ("score", 216),
        ("later_points", 5),
        ("survived", 0),
    ):
        data = deepcopy(original)
        data[0][k] = v
        with pytest.raises(ValueError):
            check(data)
    with pytest.raises(ValueError):
        check(original[:-1])


def test_paired_contrasts_from_six_public_rows_per_game():
    path = OUT / "vx03-components.csv"
    source = OUT / "vx03-followup.csv"
    doc = json.loads(path.with_suffix(".json").read_bytes())
    assert digest(path) == doc["rows_sha256"]
    assert digest(source) == doc["source_sha256"]
    old = {}
    with source.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if r["root"]:
                old[int(r["episode"]), r["arm"]] = r
    by = defaultdict(list)
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            q = {
                k: (v if k in ("cell", "root", "final") else int(v) if v else None)
                for k, v in r.items()
            }
            by[q["episode"]].append(q)
            if q["cell"] in ORIGINAL:
                ref = old.pop((q["episode"], ORIGINAL[q["cell"]]))
                assert all(ref[k] == r[k] for k in ref.keys() & r.keys())
    assert not old and len(by) == 189
    for key, value in statistics([check(rows) for rows in by.values()]).items():
        assert doc[key] == value
