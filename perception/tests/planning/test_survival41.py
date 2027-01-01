import json
import math

import pytest

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.grid41.design import PUBLIC, allocation, read
from planning.grid41.release_fit import rows
from planning.grid41.survival import ARMS, CAP, N, opening, schedule, selection
from planning.grid41.survival_report import analysis, validate


def test_same_prefix_and_distinct_panels():
    assert opening([{"current": 4}] * 75) == 64
    assert opening([{"current": 4}] * 50) == 50
    assert opening([{"current": 0}] + [{"current": 4}] * 70) == 65
    seeds = set(schedule())
    assert len(seeds) == N and 41882 not in seeds
    assert all(seeds.isdisjoint(values) for values in allocation().values())


def test_film_marks_the_actual_gate(tmp_path):
    from planning.spatial.replay_film import TITLES
    from planning.spatial.replay_frames import source

    trace = {
        "seed": 41882,
        "tokens": [4] * 65,
        "actions": [20] * 65,
        "score": 0,
        "opening": 64,
        "ticks": 3500,
        "drops": 65,
        "final": "fixture",
        "censored": 0,
        "clears": 0,
        "hold": 28,
    }
    dest = tmp_path / "film.json"

    def write():
        data = {
            "id": "life16",
            "format": "classic-life41-v1",
            "game": trace,
            "hash": digest_obj(trace),
        }
        dest.write_text(json.dumps(data))

    write()
    assert "survival41" in TITLES
    _, p, _, g = source("survival41", dest)
    assert p.actions == 41 and g["opening"] == 64 and g["rule"] == "생존 16수"
    trace["opening"] = 63
    write()
    with pytest.raises(ValueError, match="common opening"):
        source("survival41", dest)


def choice(short=False):
    # Action 0 keeps more NEXT options, 1 has better predicted survival,
    # 2 has higher total points but fails earlier in one scenario.
    result = {
        "a": 0 if short else 1,
        "two": 0,
        "life": -1 if short else 1,
        "gain": -1 if short else 2,
        "one": [3, 2, 1] + [0] * 38,
        "predicted_end": False,
        "predicted_points": 0,
        "routes": [
            [0, 3, 10, 2.0, [16] * 4 + [15], [1] * 5],
            [1, 2, 9, 1.0, [16] * 5, [0] * 5],
            [2, 9, 8, 4.0, [16] * 4 + [13], [55] * 5],
        ],
        "calls": 71 if short else CAP - 6,
    }
    if short:
        for r in result["routes"]:
            r[4] = [2] * 5
    return result


def test_horizon_ranking_and_cost():
    selection(choice(True), "life2")
    selection(choice(), "life16")
    selection(choice() | {"a": 2}, "gain16")
    with pytest.raises(ValueError, match="action"):
        selection(choice() | {"a": 2}, "life16")
    with pytest.raises(ValueError, match="cost"):
        selection(choice() | {"calls": CAP}, "life16")
    with pytest.raises(ValueError, match="spatial"):
        selection(choice() | {"one": [math.nan] * 41}, "life16")
    q = choice()
    q["routes"][1][4][2] = 17
    with pytest.raises(ValueError, match="rollout"):
        selection(q, "life16")


def test_no_next_or_no_root_survives():
    r = choice() | {
        "calls": 51,
        "one": [1] * 41,
        "routes": [[0, 0, 0, -850000, [1] * 5, [12] * 5]],
        "a": 0,
        "gain": 0,
        "life": 0,
    }
    selection(r, "life16")
    dead = r | {"calls": 41, "predicted_end": True, "one": [-1e6] * 41, "routes": []}
    selection(dead, "life16")
    with pytest.raises(ValueError, match="beam"):
        selection(dead | {"predicted_end": False}, "life16")


def test_survival_ties_use_full_path_count_then_next():
    z = choice()
    z["routes"][0][4] = [16, 16, 16, 15, 15]
    z["routes"][1][4] = [16, 16, 16, 16, 14]
    z["calls"] -= 3
    selection(z, "life16")
    z["routes"][0][4] = [16, 16, 16, 16, 14]
    z["calls"] -= 3
    selection(z | {"a": 0, "life": 0}, "life16")


def synthetic():
    for i, s in enumerate(schedule()):
        for arm in ARMS:
            n = 10 if arm == "life16" else 4
            yield {
                "seed": s,
                "index": i,
                "arm": arm,
                "opening": 160,
                "gate": "common",
                "score": 1300,
                "ticks": 9000,
                "after1024": n,
                "after1536": 0,
                "after2048": 0,
                "watermelon": 0,
                "births": 0,
                "clears": 0,
                "W_live": 1,
                "W_held": 0,
                "WM_live": 0,
                "WM_held": 0,
                "WW_live": 0,
                "missed": 0,
                "wrong": 0,
                "changed": 0,
                "different": 0,
                "censored": 0,
                "drops": 160 + n,
                "calls": (160 + n) * 71,
                "late_calls": n * 71,
                "action_hash": arm,
                "final": arm,
                "seconds": 30,
            }


def test_panel_rejects_missing_or_changed_common_prefix():
    data = list(synthetic())
    with pytest.raises(ValueError, match="matched"):
        validate(data[:-1])
    with pytest.raises(ValueError, match="gate"):
        validate([data[0] | {"gate": "other"}, *data[1:]])
    with pytest.raises(ValueError, match="invalid"):
        validate(data[:-1] + [data[-1] | {"after1024": 99}])
    with pytest.raises(ValueError, match="invalid"):
        validate([data[0], data[0], *data[2:]])


def test_published_survival_panel_or_synthetic_rule():
    path = PUBLIC / "survival41.json"
    file = path.with_suffix(".csv")
    if not path.exists():
        assert not file.exists()
        report = analysis(list(synthetic()))
        assert report["survival_rule"]
        assert report["effects"]["life16-base2"]["drops"]["delta"] == 6
        return
    report = read(path)
    assert digest(file) == report["rows_sha256"]
    for key, value in analysis(rows(file)).items():
        assert report[key] == value
    if report["no_censoring"]:
        for arm in ARMS:
            record = read(PUBLIC / f"survival41-peak-{arm}.json")
            assert record["assignment"] == report["assignment"]
            assert record["game"]["score"] == report["arms"][arm]["peak"]
            assert record["hash"] == digest_obj(record["game"])
