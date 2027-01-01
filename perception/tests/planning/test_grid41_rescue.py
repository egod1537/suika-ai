import pytest

from perception.data.schemas import digest
from planning.grid41.design import PUBLIC, allocation, read
from planning.grid41.release_fit import rows
from planning.grid41.rescue import (
    BINS,
    DOMAIN,
    N,
    PublicReplay,
    combined,
    plan_replies,
    sequence,
    summarize,
)


def test_saved_paths_and_exhaustive_fallback():
    keys = sequence()
    assert keys[:3] == (20, 0, 40)
    assert sorted(keys) == list(DOMAIN)
    deep = [[1, 30, -1, -5], [2, 7, 0, 4], [3, 30, -5, -2]]
    live = {2, 3, 5}
    tried = list(plan_replies(live, deep, [0.0] * BINS))
    assert tried[:2] == [(2, 7, True), (3, 30, True)]
    assert len(tried) == BINS * len(live)
    assert {(a, b) for a, b, _ in tried} == {(a, b) for a in live for b in DOMAIN}
    assert list(plan_replies(set(), deep, [1.0] * BINS)) == []


def test_public_prefix_forbids_hidden_queue(tmp_path):
    scene = {"turn": 1, "current_token": 2, "next_token": 4}
    for items in ([1, 2, 4, 0], [1, 2, 1], [1, 2], [7, 2, 4]):
        with pytest.raises(ValueError, match="history"):
            PublicReplay(tmp_path / "queue.json", [0], items, scene)


def examples():
    return [
        {
            "index": i,
            "seed": s,
            "mass": 1200,
            "drops": 200,
            "score": 1950,
            "seconds": 5.0,
            "action": 30,
            "missed": 1,
            "predicted": 8,
            "survived": 7,
            "overlap": 4,
            "beam": 3,
            "beam_live": 1,
            "saved_pairs": 1,
            "next_trials": 1,
            "witness_a": 31,
            "witness_b": 18,
            "anticipated": 1,
            "prefix_replays": 44,
        }
        for i, s in enumerate(allocation()["train"][:N])
    ]


def test_recovery_categories_and_missing_reply_guard():
    data = examples()
    data[0].update(
        survived=0,
        overlap=0,
        beam_live=0,
        saved_pairs=0,
        next_trials=0,
        witness_a=-1,
        witness_b=-1,
        anticipated=0,
        prefix_replays=42,
    )
    data[1].update(
        saved_pairs=0,
        next_trials=BINS * 7,
        witness_a=-1,
        witness_b=-1,
        anticipated=0,
        prefix_replays=42 + BINS * 7,
    )
    data[2].update(saved_pairs=0, anticipated=0, next_trials=2, prefix_replays=45)
    data[3].update(anticipated=0)
    q = summarize(data, 0)
    assert q["all"] == {
        "dead": 1,
        "one_only": 1,
        "another_pair": 1,
        "saved_warned": 1,
        "saved_safe": N - 4,
    }
    assert q["two_survivor"] == N - 2 and q["predictor_missed"] == N
    data[1]["next_trials"] -= 1
    data[1]["prefix_replays"] -= 1
    with pytest.raises(ValueError, match="terminal"):
        summarize(data, 0)


def test_only_the_training_cohort_enters_the_report():
    data = examples()
    data[0]["seed"] = allocation()["validation"][0]
    with pytest.raises(ValueError, match="terminal"):
        summarize(data, 0)
    path = PUBLIC / "grid41-rescue.json"
    if path.is_file():
        doc = read(path)
        assert doc["rows_sha256"] == digest(path.with_suffix(".csv"))
        for k, v in combined(rows(path.with_suffix(".csv"))).items():
            assert doc[k] == v
