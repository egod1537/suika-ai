"""Validate a strict 64-call budget and distinguish a missing root from ranking."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import pytest

from perception.data.schemas import digest
from planning.spatial.next_report import BUDGET, WIDTH, fallback
from planning.state import seed_for


def test_terminal_fallback_can_only_see_the_unspent_prefix():
    index = 3
    options = np.linspace(0, 511, BUDGET).round().astype(int).tolist()
    rng = np.random.default_rng(
        seed_for("spatial-tie", seed_for("spatial-branch", index))
    )
    rng.shuffle(options)
    q = dict(first_live=0, calls=WIDTH, first_candidates=WIDTH)
    trial = dict(options=options, terminal=[True] * 64, raw=[0] * 64, e=[0.0] * 64)
    trial["terminal"][48] = False
    trial["raw"][48] = 9999
    assert fallback(trial, q, index, True) is None
    trial["terminal"][0] = trial["terminal"][47] = False
    trial["e"][47] = 0.9
    assert fallback(trial, q, index, True) == options[47]
    assert fallback(trial, q, index, False) == options[0]
    for bad in (dict(q, calls=17), dict(q, first_live=1), dict(q, first_candidates=15)):
        with pytest.raises(ValueError):
            fallback(trial, bad, index, True)
    with pytest.raises(ValueError, match="order"):
        fallback(trial, q, index + 1, False)


def test_released_decisions_are_paired_and_recomputable():
    out = Path(__file__).resolve().parents[3] / "docs/research/v01"
    data = json.loads((out / "next-development.json").read_bytes())
    path = out / "next-development.csv"
    assert digest(path) == data["rows_sha256"]
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({q["index"] for q in rows}) == data["roots"] == 840
    assert len({q["episode"] for q in rows}) == data["episodes"] == 210
    assert Counter(q["case"] for q in rows) == data["cases"]
    for label, arm in data["means"].items():
        for key, mean in arm.items():
            assert fmean(float(q[label + "_" + key]) for q in rows) == pytest.approx(
                mean
            )
    for label, result in data["fallback"].items():
        base = label.split("_")[0]
        changed = [
            int(q["index"]) for q in rows if q[label + "_action"] != q[base + "_action"]
        ]
        assert changed == result["changed"] == [18, 358, 740, 780]
        for r in rows:
            assert int(r[base + "_calls"]) <= int(r[label + "_calls"]) <= 64
            if int(r["index"]) in changed:
                assert int(r[base + "_live16"]) == 0 and int(r["live64"]) > 0
                assert int(r[base + "_calls"]) == 16 and int(r[label + "_calls"]) == 64
                assert float(r[label + "_survived_1"]) == 1
            else:
                assert float(r[label + "_score_20"]) == float(r[base + "_score_20"])
