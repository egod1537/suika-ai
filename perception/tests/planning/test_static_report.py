"""Reject contaminated source games, unverifiable pairings and post-terminal score."""

import copy
import csv
import json
import statistics
from pathlib import Path

import pytest

from perception.data.schemas import digest
from planning.spatial.static_report import (
    FIELDS,
    STREAMS,
    check_path,
    common_streams,
    partitions,
    rows_for,
)


def play(stream=0, n=3):
    return dict(
        stream=stream,
        actions=[13] * n,
        tokens=[1, 2, 3, 4, 0][:n],
        outcomes=[
            dict(
                horizon=h,
                ticks=n * 35,
                drops=n,
                score=6,
                high_gain=1,
                longest_chain=2,
                clears=0,
                survived=False,
                censored=False,
            )
            for h in (5, 20, 50)
        ],
    )


ROOT = dict(
    index=0, current=1, next=2, split="train", episode_seed=42, state_hash="abcdef"
)


def test_replay_after_loss_must_remain_constant():
    row = play()
    assert check_path(ROOT, row) == [1, 2, 3]
    for field, new in (
        ("score", 7),
        ("ticks", 141),
        ("survived", True),
        ("drops", 4),
        ("censored", True),
        ("longest_chain", 3),
    ):
        invalid = copy.deepcopy(row)
        invalid["outcomes"][-1][field] = new
        with pytest.raises(ValueError):
            check_path(ROOT, invalid)
    for field, new in (
        ("actions", [0, 5, 512]),
        ("tokens", [1, 0, 2]),
        ("tokens", [1, 2]),
    ):
        with pytest.raises(ValueError):
            check_path(ROOT, dict(row, **{field: new}))


def test_common_future_checks_longest_prefix_and_all_streams():
    groups = [[play(j, n) for j in range(STREAMS)] for n in (1, 3, 4, 5)]
    assert common_streams(ROOT, groups) == (1 + 3 + 4) * STREAMS
    groups[2][-1]["tokens"][3] = 2
    with pytest.raises(ValueError, match="future token mismatch"):
        common_streams(ROOT, groups)
    groups[2][-1] = play(STREAMS - 2)
    with pytest.raises(ValueError, match="shuffled"):
        common_streams(ROOT, groups)
    groups[2].pop()
    with pytest.raises(ValueError, match="missing"):
        common_streams(ROOT, groups)


def test_grouped_splits_and_archival_overlap():
    other = dict(ROOT, index=1, state_hash="abcdff")
    rare = dict(ROOT, index=0, state_hash="bbcccc", split="diagnostic")
    assert partitions([ROOT, other], [rare]) == ({42: "train"}, {42})
    with pytest.raises(ValueError, match="episode split"):
        partitions([ROOT, dict(other, split="test")], [rare])
    with pytest.raises(ValueError, match="duplicate"):
        partitions([ROOT], [dict(rare, state_hash=ROOT["state_hash"])])


def test_equal_branch_has_zero_effect_and_no_imagined_outcomes():
    meta = dict.fromkeys(FIELDS, 0)
    item = dict(snapshot=ROOT["state_hash"], samples=[play(i) for i in range(STREAMS)])
    trial = dict(
        options=[13, 32],
        terminal=[False, True],
        raw=[6, 0],
        root=0.4,
        e=[0.2, 0],
        g0=13,
        g1=13,
    )
    rec = dict(trial=trial, outcomes={})
    args = ([ROOT], [meta], [[item], [item]], [rec], {42})
    rows, pairs, verified = rows_for(*args)
    assert rows[0]["shared_episode_seed"] and rows[0]["score-greedy_score_50"] == 6
    assert verified == 3 * STREAMS
    assert list(pairs[0]["delta"].values()) == [0.0] * 6
    rec["outcomes"]["g0"] = item["samples"]
    with pytest.raises(ValueError, match="tie replay"):
        rows_for(*args)


def check_release(stem, groups):
    root = Path(__file__).resolve().parents[3] / "docs/research/v01"
    report = json.loads((root / (stem + ".json")).read_bytes())
    path = root / (stem + "-roots.csv")
    assert digest(path) == report["roots_sha256"]
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert report["checked_stream_groups"] == len(rows) * STREAMS
    assert report["checked_token_values"] >= len(rows) * STREAMS
    assert report["inputs"]["overlap"] == dict(train=24, val=10, test=8, outside=35)
    for name, games, case in groups:
        sample = [q for q in rows if case(q)]
        block = report[name]
        assert len(sample) == block["ppo"]["n"] == block["score-greedy"]["n"]
        assert (
            len({q["episode_seed"] for q in sample}) == games == block["ppo"]["games"]
        )
        for k in ("ppo", "score-greedy"):
            for key, value in block[k]["means"].items():
                assert statistics.fmean(
                    float(q[k + "_" + key]) for q in sample
                ) == pytest.approx(value)
        assert statistics.fmean(
            float(q["ppo_score_20"]) - float(q["score-greedy_score_20"]) for q in sample
        ) == pytest.approx(block["ppo_minus_greedy"]["score_20"]["mean"])


def test_released_high_is_reported_separately():
    check_release(
        "static-high",
        [
            ("all_high", 77, lambda r: True),
            ("unique_high", 35, lambda r: r["shared_episode_seed"] == "False"),
        ],
    )


def test_released_main_uses_distinct_episodes_and_reports_overlap_sensitivity():
    check_release(
        "static",
        [
            ("development", 210, lambda r: r["split"] != "test"),
            ("test", 40, lambda r: r["split"] == "test"),
            (
                "unique_test",
                32,
                lambda r: r["split"] == "test" and r["shared_episode_seed"] == "False",
            ),
            ("pooled", 250, lambda r: True),
        ],
    )
