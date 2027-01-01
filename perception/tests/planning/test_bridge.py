"""Protect actual NEXT, equal costs, eligibility, and ID-free proposal generation."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.spatial.bridge import (
    PLAN,
    SIDES,
    analyze,
    choose,
    read_rows,
    replies,
    verify,
)
from planning.spatial.nudge_timing import collect, compare, parse

OUT = Path(__file__).resolve().parents[3] / "docs/research/v01"
XS = np.linspace(0.444, 5.604, 512)
LEGAL = np.arange(512)
RADII = (0.23, 0.30, 0.42)
CENTERS = ((0, 0), (0, 0), (0.02104875, -0.04592437))
FRUIT = [(2.1, 5.1, 1), (2.9, 5.1, 2)]


def test_eligible_pair_current_and_visible_preview():
    q = choose(LEGAL, XS, 0, FRUIT, 1, RADII)
    assert q["direction"] == 1 and q["offset"] == 42
    assert q == choose(LEGAL, XS, 0, FRUIT[::-1], 1, RADII)
    reflected = [(XS[0] + XS[-1] - x, y, k) for x, y, k in FRUIT]
    mirror = choose(LEGAL, XS, 0, reflected, 1, RADII)
    assert mirror["mid"] == 511 - q["mid"] and mirror["direction"] == -1
    assert choose(LEGAL, XS, 1, FRUIT, 1, RADII) is None
    assert choose(LEGAL, XS, 0, FRUIT, 3, RADII) is None
    assert choose(LEGAL, XS, 0, FRUIT[:1], 0, RADII) is None
    assert choose(LEGAL, XS, 0, [FRUIT[0], (4.2, 5.1, 2)], 1, RADII) is None
    with pytest.raises(ValueError, match="grid"):
        choose(LEGAL[1:], XS, 0, FRUIT, 2, RADII)


def test_replies_accept_only_position_and_kind_and_preserve_three_legal_actions():
    objects = FRUIT + [(3.2, 5.2, 1), (4.1, 5.1, 1)]
    x, y = 3.1, 5.15

    def rule(objs, k=1):
        return replies(LEGAL, XS, k, objs, (x, y), RADII, CENTERS)

    a = rule(objects)
    assert a == rule(objects[::-1]) and a[1] == np.argmin(abs(XS - 3.2))
    assert rule([])[1] == np.argmin(abs(XS - x))
    assert rule(FRUIT, 2)[1] == np.argmin(
        abs(XS + (CENTERS[2][0] - CENTERS[2][1]) / np.sqrt(2) - 2.9)
    )
    for z in (XS[0], XS[-1]):
        l, c, r = rule([(z, 5, 1)])
        assert 0 <= l < c < r < 512 and c - l == r - c


def test_no_deleted_loss_swapped_preview_or_extra_probe():
    raw = read_rows(OUT / "vx03-study.csv")
    first = [q for q in raw if q["seed"] == raw[0]["seed"]]
    assert len(first) == 6
    for key, v in (
        ("preview", 2),
        ("action", 2),
        ("reply", first[1]["reply"]),
        ("hits", 2),
        ("first_dead", 1),
    ):
        invalid = deepcopy(first)
        invalid[0][key] = v
        with pytest.raises(ValueError):
            verify(invalid, 64)
    with pytest.raises(ValueError, match="placement"):
        verify(first[:3], 64)
    dead = next(q for q in raw if q["first_dead"])
    p = [dict(r) for r in raw if r["seed"] == dead["seed"]]
    next(q for q in p if q["first_dead"])["live"] = 1
    with pytest.raises(ValueError, match="loss"):
        verify(p, 64)


def test_vx03_public_tables_can_be_recomputed_by_game_not_reply():
    doc = json.loads((OUT / "vx03.json").read_bytes())
    cfg = json.loads(PLAN.read_bytes())
    assert cfg["scheduler_enabled"] is False and digest_obj(cfg) == doc["plan"]
    for label, key, width in (("study", "previous", 64), ("fixed16", "current", 512)):
        file = OUT / f"vx03-{label}.csv"
        report = doc[key]
        assert digest(file) == report["sha256"]
        rows = read_rows(file)
        recomputed = analyze(rows, width)
        assert recomputed["groups"] == report["groups"]
        assert recomputed["second_probes"] == report["second_probes"]
        assert report["groups"]["all"]["n"] == sum(
            report["groups"][k]["n"] for k in ("0", "1", "2")
        )
    original = doc["previous"]
    assert original["second_probes"] == 1251
    assert original["groups"]["all"]["n"] == 209
    subgroup = original["groups"]["1"]
    assert subgroup["n"] == 72 and [subgroup["total"][s]["strict"] for s in SIDES] == [
        40,
        51,
    ]
    assert doc["current"]["groups"]["all"]["n"] + len(doc["current"]["excluded"]) == 128


def test_vx02_untouched_wait_and_equal_elapsed_ticks():
    doc = json.loads((OUT / "vx02-time.json").read_bytes())
    path = OUT / "vx02-time.csv"
    assert doc["rows_sha256"] == digest(path)
    records = parse(path)
    groups = collect(records)
    assert len(groups) == 251
    for t in (53, 80):
        assert doc["timings"][str(t)] == compare(groups, t)
    assert doc["timings"]["80"]["outer_minus"]["wait"]["shared_pairs"] == dict(
        earlier=5, tied=61, later=1, n=67
    )
    with pytest.raises(ValueError):
        collect(records[:-1])
    with pytest.raises(ValueError):
        collect(records + records[:1])
    next(r for r in records if r["side"] == "wait")["action"] = 0
    with pytest.raises(ValueError, match="wait"):
        collect(records)
