import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from perception.data.schemas import digest
from planning.long_horizon.training_exposure import STAGES, exposures, prefixes, segment


def test_only_pre_drop_mass_counts():
    assert exposures(210, 0, 210) == 0
    assert exposures(210, 0, 0) == 0
    assert exposures(210, 0, 206) == 4
    assert exposures(208, 0, 206) + exposures(210, 208, 206) == 4
    assert exposures(210, 206, 206) == 4
    with pytest.raises(ValueError):
        exposures(210, 210, 210)


def test_never_assign_a_future_crossing_to_an_observed_prefix(monkeypatch):
    games = [{"seed": 5, "drops": 192}]

    def run(exe, **kw):
        assert kw["input"] == "0 5 192\n"
        return SimpleNamespace(stdout=run.line)

    monkeypatch.setattr("subprocess.run", run)
    run.line = "0 1538 1530 163 192 0"
    assert prefixes(None, games) == [(1538, 1530, 163, 192, 0)]
    for line in [
        "0 1538 1530 163 191 0",
        "0 1538 1530 163 192 193",
        "0 1538 1532 163 192 0",
        "1 1538 1530 163 192 0",
    ]:
        run.line = line
        with pytest.raises(ValueError):
            prefixes(None, games)


def game(n, ver, ended):
    return {
        "slot": 0,
        "episode_id": 0,
        "seed": 373,
        "cycle_id": 0,
        "start_drop": 0,
        "end_drop": n,
        "drops": n,
        "decisions": n,
        "status": "gameover" if ended else "censored",
        "ticks": n * 16,
        "score_delta": n * 7,
        "first_watermelon": None,
        "model_version": ver,
        "policy_version": ver,
    }


def model(begin):
    n = (begin + 1) * 128
    return {
        "job": str(begin),
        "seed": 91,
        "design": {
            "begin_epoch": begin,
            "end_epoch": begin + 1,
            "arm": "d",
            "stage": begin + 3,
        },
        "run": {
            "trainer": {"envs": 1, "horizon": 128},
            "env": {"hold_mode": "fixed_drop"},
            "initialization": {"previous": {"job": "0"}},
            "counters": {
                "total_waits": 0,
                "errors": 0,
                "total_removals": 0,
                "total_ticks": n * 16,
                "decisions": n,
                "total_drops": n,
                "total_episodes": int(begin > 0),
                "total_completed_score": n * 7 if begin else 0,
                "top_tier_games": 0,
            },
        },
    }


def test_carry_in_and_terminal_drop_are_not_counted_twice():
    start, finish = model(0), model(1)
    tail = [game(128, 0, False)]
    a, ids = segment(start, [], tail, [(1102, 1101, 115, 0, 0)])
    assert ids == [0] and a["completed"] == a["W_live"] == 0 and a["W_decisions"] == 13
    parent = (start, tail, ids)
    end = [game(256, 1, True)]
    observations = [(2050, 2042, 115, 181, 256)]
    b, _ = segment(finish, end, [], observations, parent)
    assert b["W_decisions"] == b["actions"] == 128
    assert b["WM_decisions"] == 75
    assert b["W_live"] == b["WM_live"] == b["WW_ready"] == 1
    assert b["WW_live"] == b["WW_rollouts"] == b["WW_decisions"] == 0
    assert a["W_rollouts"] + b["W_rollouts"] == 2
    with pytest.raises(ValueError, match="continuation"):
        segment(finish, [dict(end[0], seed=538)], [], observations, parent)
    with pytest.raises(ValueError, match="version"):
        segment(finish, [dict(end[0], policy_version=0)], [], observations, parent)
    with pytest.raises(ValueError, match="uninterrupted"):
        segment(finish, end, [], observations)
    finish["run"]["counters"]["total_removals"] = 1
    with pytest.raises(ValueError, match="uninterrupted"):
        segment(finish, end, [], observations, parent)


def test_public_exposure_matches_every_training_segment():
    out = Path(__file__).resolve().parents[3] / "docs/research/v01"
    path = out / "training-exposure.csv"
    src = out / "training-runs.json"
    report = json.loads(path.with_suffix(".json").read_bytes())
    assert report["rows_sha256"] == digest(path)
    assert report["training_sha256"] == digest(src)
    assert report["replay_sha256"] == digest(out / "stages-core.csv")
    assert report["replay_checks"] == 6264
    jobs = {m["job"]: m for m in json.loads(src.read_bytes())["models"]}
    with path.open(encoding="utf8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert set(jobs) == set(report["inputs"]) == {r["job"] for r in rows}
    assert len(rows) == len(jobs)
    saved = {r["job"]: int(r["carry_out"]) for r in rows}
    for row in rows:
        m = jobs[row["job"]]
        parent = m["run"]["initialization"].get("previous", {}).get("job")
        prev = jobs[parent]["run"]["counters"] if parent else {}
        now = m["run"]["counters"]
        r = {k: int(v) for k, v in row.items() if k not in ("arm", "job")}
        assert r["carry_in"] == saved.get(parent, 0)
        assert r["stage"] == m["design"]["stage"] and row["arm"] == m["design"]["arm"]
        assert r["train_seed"] == m["seed"]
        for key, col in (
            ("actions", "total_drops"),
            ("ticks", "total_ticks"),
            ("birth_games", "top_tier_games"),
            ("completed", "total_episodes"),
            ("completed_score", "total_completed_score"),
        ):
            assert r[key] == now[col] - prev.get(col, 0)
        assert not now["total_removals"] and not now["total_waits"]
        assert r["actions"] == 2048 * r["rollouts"]
        assert r["WM_live_with_birth_in_game"] <= min(r["WM_live"], r["birth_games"])
        assert r["max_seen"] < r["max_including_tails"]
        for key in STAGES:
            assert 0 <= r[key + "_live"] <= r[key + "_ready"] <= r["completed"]
            assert 0 <= r[key + "_rollouts"] <= r["rollouts"]
            assert (
                r[key + "_rollouts"]
                <= r[key + "_decisions"]
                <= 2048 * r[key + "_rollouts"]
            )
            assert bool(r[key + "_decisions"]) == (
                r["max_seen"] >= report["thresholds"][key]
            )
