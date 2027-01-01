"""Synthetic inventory checks and a fresh audit using only public tables."""

import csv
import json
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path

import pytest

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.long_horizon.inventory_report import calculate, combine, flatten, source
from planning.spatial.score_balance import (
    GOAL,
    SCORES,
    VALUE,
    amount,
    by_kind,
    check,
    first_watermelon,
    inspect,
    needed,
)

DATA = Path(__file__).resolve().parents[3] / "docs/research/v01"


def test_balance_identity_includes_last_removal():
    assert GOAL == 2048
    assert tuple(json.loads(CLASSIC.read_bytes())["score_table"]) == SCORES
    for n, (v, p) in enumerate(zip(VALUE, SCORES, strict=True)):
        successor = VALUE[n + 1] if n + 1 < len(VALUE) else 0
        assert 2 * v - successor == GOAL * p
    assert VALUE[-1] == GOAL * 33
    with pytest.raises(ValueError):
        amount([0, 0, 0, 0, -1])
    with pytest.raises(ValueError):
        by_kind([0, 0, 1, 0, 1], [0] * 11)


@cache
def possible(inventory, target):
    """Independent exhaustive graph over all useful lower-tier merges."""
    if inventory[target]:
        return 0
    lengths = []
    for kind in range(target):
        if inventory[kind] >= 2:
            child = list(inventory)
            child[kind] -= 2
            child[kind + 1] += 1
            cost = possible(tuple(child), target)
            if cost is not None:
                lengths.append(1 + cost)
    return min(lengths, default=None)


def test_minimum_leaf_count_matches_exhaustive_merging():
    for stock in product(range(4), repeat=5):
        for target in range(5):
            assert needed(stock, target) == possible(stock, target)
    assert needed([0] * 9 + [2, 0]) == 1
    assert needed([0] * 10 + [1], 9) is None
    assert needed([1023] + [0] * 10) is None
    assert needed([1024] + [0] * 10) == 1023


def trace(n, delay=0):
    """Each fruit has mass 16. The 64th can start a watermelon or stop at melons."""
    merges, scores, seen = [], [], defaultdict(list)
    tick = points = 0
    for drop in range(1, n + 1):
        seen[4].append((drop, None))
        for k in range(4, 11):
            if k == 9 and drop <= 64 + delay - 1:
                continue
            while len(seen[k]) >= 2:
                (x, px), (y, py) = seen[k].pop(), seen[k].pop()
                tick += 1
                points += SCORES[k]
                ident = str(tick)
                child = 1000 + tick if k < 10 else None
                if child:
                    seen[k + 1].append((child, ident))
                merges.append(
                    {
                        "first": x,
                        "second": y,
                        "parents": [p for p in [px, py] if p],
                        "id": ident,
                        "tick": tick,
                        "drop": drop,
                        "points": SCORES[k],
                        "kind": min(k + 1, 10),
                        "child": child,
                        "clear": k == 10,
                    }
                )
        scores.append(points)
        tick += 20
    return {"scores": scores, "tokens": [4] * n, "merges": merges}


def public(n, delay=0):
    replay = trace(n, delay)
    incoming, book, gap = inspect(replay, n - 1)
    game = {
        "job": "x",
        "train_seed": 2,
        "seed": 3,
        "episode": 0,
        "score": book.points,
        "merges": len(replay["merges"]),
        "number_removed": len(book.clears),
        "watermelon": bool(book.births),
        "drops": n,
        "ticks": n * 24,
        "live_through": n - 1,
        "total_mass": book.total,
        "live_mass": book.live_mass,
        "first_high_stage_drop": next(iter(book.births), None),
        "W_held": book.held.get("W"),
        "W_eligible": book.eligible.get("W"),
    }
    return game, flatten(game, incoming, book, gap)


def test_repeat_removal_and_merges_by_kind():
    original = trace(256)
    incoming, book, gap = inspect(original, 255)
    assert book.clears == [128, 256]
    assert not sum(book.counts)
    assert gap["closest_drop"] == 64
    assert gap["birth_tick"] - gap["newer_tick"] == 1
    assert gap["pair_drop"] is None
    assert check(
        incoming, book.counts, score=book.points, clears=2, merges=254, mass=4096
    ) == [0, 0, 0, 0, 128, 64, 32, 16, 8, 4, 2]
    with pytest.raises(ValueError):
        check(incoming, book.counts, score=book.points, clears=1, merges=254, mass=4096)
    original["scores"][10] += 1
    with pytest.raises(ValueError, match="within replay"):
        inspect(original, 255)


def test_loss_on_birth_is_not_live_inventory():
    g, rec = public(64)
    q = combine(g, rec)
    assert q["birth"] == 64
    assert q["held"] is None
    assert q["closest_need"] is None
    assert q["parent_tick_lag"] == 1
    assert q["parent_drop_lag"] == 0
    g, rec = public(69, delay=5)
    q = combine(g, rec)
    assert (q["pair"], q["frames"], q["birth"], q["held"]) == (64, 5, 69, None)
    assert q["closest_need"] == 1


def test_same_pair_waits_until_later_drop():
    g, rec = public(70, delay=5)
    q = combine(g, rec)
    assert (q["pair"], q["frames"], q["parent_drop_lag"]) == (64, 5, 5)
    assert q["crossing_need"] == 1 and q["closest_need"] == 0
    assert q["held"] == q["birth"] == 69
    assert q["entered"] - q["remaining"] == q["score"]
    for k, val in (
        ("entered", 0),
        ("remaining", 0),
        ("pair_drop", None),
        ("crossing_need", 2),
        ("closest_drop", 68),
        ("closest_10", 0),
        ("newer_tick", 0),
        ("birth_tick", g["ticks"] + 1),
        ("in_3", 10),
        ("end_5", 99),
        ("seed", 1),
    ):
        with pytest.raises(ValueError):
            combine(g, rec | {k: val})


def test_use_actual_parent_ids_for_watermelon():
    events = trace(64)["merges"]
    fake = {
        "kind": 9,
        "child": 5000,
        "id": "extra",
        "tick": events[-1]["tick"],
        "drop": 64,
    }
    correct = first_watermelon(events)
    assert first_watermelon(events[:-1] + [fake, events[-1]]) == correct
    events[-1]["first"] = 5000
    with pytest.raises(ValueError):
        first_watermelon(events[:-1] + [fake, events[-1]])


def test_released_tables_are_exhaustive_and_reproducible():
    files = sorted(DATA.glob("*-inventory.json"))
    assert DATA / "fresh-p3-inventory.json" in files
    for f in files:
        label = f.name.removesuffix("-inventory.json")
        facts = json.loads(f.read_bytes())
        meta, groups = source(DATA, label)
        path = f.with_suffix(".csv")
        assert facts["rows_sha256"] == digest(path)
        assert facts["profile"] == meta["profile"]
        assert facts["credit_units"] == list(VALUE)
        assert facts["games_sha256"] == meta["games_sha256"]
        with path.open(encoding="utf8", newline="") as src:
            observed = calculate(meta, groups, csv.DictReader(src))
        assert observed["summary"]["games"] == meta["games"]
        assert observed == {k: facts[k] for k in observed}
