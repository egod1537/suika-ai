"""Recompute the single-intervention study from its release, preserving null arms."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.spatial import bridge_followup as vx

OUT = Path(__file__).resolve().parents[3] / "docs/research/v01"


def episode():
    arms = {}
    for i, (name, count) in enumerate(zip(vx.ARMS, (40, 42, 41), strict=True)):
        arms[name] = dict(
            tokens=[0] * 40 + [1, 2][: count - 40],
            actions=[83] * 39 + [95 + i, 80, 80][: count - 39],
            drops=count,
            score=45 + i,
            placement=95 + i,
            ticks=16 * count,
            reply=80 if count > 40 else None,
            strict=int(name == "outside"),
            survived=int(count > 41),
            points=4 + i,
            watermelon=0,
            clear=0,
        )
    return dict(
        root="original", opportunity=dict(turn=40, preview=1), seed=91, arms=arms
    )


def test_first_and_second_deaths_are_failures_and_earlier_moves_match():
    original = episode()
    assert vx.verify(original, 91)
    for key, value in (
        ("strict", 1),
        ("survived", 1),
        ("reply", 80),
        ("placement", 44),
        ("actions", [91] * 39 + [95]),
        ("tokens", [3] + [0] * 39),
    ):
        sample = deepcopy(original)
        sample["arms"]["toward"][key] = value
        with pytest.raises(ValueError):
            vx.verify(sample, 91)
    original["opportunity"]["preview"] = 2
    with pytest.raises(ValueError, match="eligibility"):
        vx.verify(original, 91)


def test_policy_intervenes_at_most_twice_with_the_visible_center(monkeypatch):
    choice = dict(mid=120, offset=10, direction=-1, berry=(1, 2, 1))
    monkeypatch.setattr(vx, "actor_move", lambda *_: 333)
    monkeypatch.setattr(vx, "public_inputs", lambda *_: ([], [], 1, []))
    monkeypatch.setattr(vx, "replies", lambda *_: (61, 73, 85))
    from types import SimpleNamespace

    def action(name, turn):
        return vx.public_action(
            name, turn, None, SimpleNamespace(radii=[]), None, None, choice, None
        )

    assert [action("toward", t) for t in range(4)] == [110, 73, 333, 333]
    assert [action("outside", t) for t in range(4)] == [130, 73, 333, 333]
    assert [action("unchanged", t) for t in range(4)] == [333] * 4
    monkeypatch.setattr(vx, "public_inputs", lambda *_: ([], [], 2, []))
    with pytest.raises(ValueError, match="strawberry"):
        action("outside", 1)


def test_full_cohort_repeats_unmodified_policy_and_performs_exact_test():
    q = episode()
    other = dict(
        seed=93, root=None, opportunity=None, arms={"unchanged": q["arms"]["unchanged"]}
    )
    assert not vx.verify(other, 93)
    results = vx.stats([q, other])["comparisons"]["outside-toward"]
    assert results["score"]["delta"] == 1 and results["all_score"]["delta"] == 0.5
    assert results["all_score"]["ties"] == 1
    assert vx.exact(0, 0) == vx.exact(10, 10) == 1
    assert vx.exact(1, 9) == vx.exact(9, 1) == 22 / 1024


def test_frozen_plan_and_public_episodes_reproduce_the_paired_comparisons():
    cfg, seeds = vx.design()
    report = json.loads((OUT / "vx03-followup.json").read_bytes())
    path = OUT / "vx03-followup.csv"
    assert report["design"]["seed_hash"] == digest_obj(seeds)
    assert report["design"]["plan"] == digest_obj(cfg)
    assert report["rows_sha256"] == digest(path)
    assert len(set(seeds)) == report["n"] == 1024
    by_seed = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            assert seeds[int(r["episode"])] == seed
            opportunity = (
                dict(turn=int(r["turn"]), preview=int(r["preview"]))
                if r["turn"]
                else None
            )
            q = by_seed.setdefault(
                seed, dict(seed=seed, opportunity=opportunity, root=r["root"], arms={})
            )
            assert (q["opportunity"], q["root"]) == (opportunity, r["root"])
            s = r["arm"]
            assert s not in q["arms"]
            q["arms"][s] = {k: int(r[k]) for k in vx.FIELDS if r[k]}
    assert list(by_seed) == seeds
    for q in by_seed.values():
        mark = q["opportunity"]
        eligible = bool(mark and mark["preview"] == 1)
        assert bool(q["root"]) == eligible
        assert set(q["arms"]) == (set(vx.ARMS) if eligible else {"unchanged"})
        if eligible:
            assert mark["turn"] >= 40
            for a in q["arms"].values():
                assert 0 <= a["strict"] <= a["survived"] <= 1
                assert a["survived"] == int(a["drops"] > mark["turn"] + 1)
    for k, v in vx.stats(list(by_seed.values())).items():
        assert report[k] == v
