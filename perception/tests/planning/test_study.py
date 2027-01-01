import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from experiment_runtime.paths import REPO
from experiment_runtime.studies import CLASSIC, matrix, resolve
from planning.cycles import Cycles, geometry, quality
from planning.study_stats import paired, summarize


def test_only_external_drop_cap_changes():
    actual = json.loads(CLASSIC.read_bytes())
    base = json.loads((REPO / "configs/steam-classic-512.json").read_bytes())
    assert actual == base | dict(max_episode_turns=200000)


def test_cycle_ticks_dedupe_and_continuity():
    p = SimpleNamespace(width=6.0, height=9.0, K=3, radii=(0.4, 0.8, 1.0))
    env = matrix()["env"]
    log = Cycles(2, "model", p, env)
    first = dict(
        tick=13,
        first=2,
        second=3,
        input_type=1,
        result_type=2,
        result_id=11,
        x=1.5,
        y=1.0,
        points=20,
    )
    pair = dict(
        tick=17,
        first=11,
        second=10,
        input_type=2,
        result_type=None,
        result_id=None,
        x=2.0,
        y=1.0,
        points=40,
    )
    later = first | dict(tick=22, first=14, second=15, result_id=16)
    info = dict(
        merge_events=[first, pair, pair, later],
        turn=15,
        score=80,
        removal_boards=[dict(tick=17, objects=[[2.0, 0.4, 0]])],
    )
    log.step(info, 17, value=1.0)
    assert len(log.rows) == 1
    c = log.rows[0]
    assert (
        c["end_tick"] == 17
        and c["score_delta"] == 60
        and c["first_watermelon"][0] == 0.25
    )
    assert c["residual"]["height"] == 0.8 and c["value_before_action"] == 1.0
    log.finish(29, 16, 18, "censored")
    assert log.rows[1]["ticks"] == 12 and log.rows[1]["score_delta"] == 20
    assert (
        log.rows[1]["start_drop"] == 15 and log.rows[1]["first_watermelon"] is not None
    )
    assert log.rows[1]["status"] == "censored"
    for items in ([], [[1.1, 0.8, 1], [5.7, 0.5, 0]]):
        a = geometry(items, p, env)
        assert a == geometry([[p.width - x, y, k] for x, y, k in items[::-1]], p, env)
        assert 0 <= quality(a, p, env, [0.5, 0.25, 0.25]) <= 1


def test_bootstrap_pairs_and_exclusions():
    rows = [
        dict(
            seed=s,
            termination_reason="gameover",
            illegal=0,
            score=s,
            number_removed=0,
            runtime_s=1,
            drops=10,
            ticks=50,
        )
        for s in range(10)
    ]
    other = [x | dict(score=x["score"] + 10) for x in rows[::-1]]
    rule = matrix()["selection"]
    r = paired(rows, other, rule, 42)
    assert r["n"] == 10 and r["ci_mean"] == [10, 10] and r["decision"] == "candidate"
    other[1]["ticks"] = 49
    assert paired(rows, other, rule, 42)["decision"] == "hold"
    other[1]["termination_reason"] = "observation_failure"
    assert paired(rows, other, rule, 42)["excluded"] == 1
    with pytest.raises(ValueError):
        paired(rows, other[:-1], rule, 42)
    with pytest.raises(ValueError):
        paired(rows, rows + rows, rule, 42)


def test_short_classic_mcts_with_live_decision():
    pytest.importorskip("merge_sim")
    from planning.study_eval import play

    for name in ("m00", "m01"):
        study = resolve(matrix(), name, "benchmark")
        study["env"]["decision_limit_eval"] = 4
        study["search"]["simulations"] = 3
        row = play((study, 3, name, time.monotonic() + 10))
        assert row["termination_reason"] == "decision_limit"
        assert row["decisions"] == 4 == row["drops"] and row["simulations"] == 12
        assert row["ticks"] == sum(row["durations"])
        assert row["cycles"][0]["status"] == "censored"
        result = summarize([row], 0.5, "val")
        assert result["natural_n"] == 0 and result["mean_final_score"] is None
        assert result["median_score"] == row["score"]
        assert np.isfinite(result["p95_ms"]) and result["success_rate"] == 0


def test_decision_wall_budget_and_multi_seed_screen():
    from planning.study_selection import at_time, crossed, frontier

    curve = [
        dict(
            epoch=i,
            wall_seconds=i * 10.0,
            val_score=v,
            val_p95_ms=8.0,
            eligible_for_export=True,
        )
        for i, v in enumerate([80, 140, 120, 170], 1)
    ]
    assert at_time(curve, 32, 40)["epoch"] == 2
    assert at_time(curve, 9, 40) is None
    assert at_time(curve, 45, 4) is None
    with pytest.raises(ValueError):
        at_time(curve[::-1], 30, 40)
    row = dict(
        id="a", median=110, drops=22, samples_s=900, negative_p95=-1, negative_rss=-1024
    )
    assert frontier(
        [
            row,
            row | dict(id="b", median=80),
            row | dict(id="c", median=80, drops=33),
            dict(id="no"),
        ]
    ) == ["a", "c"]

    def population(d):
        return {
            seed: [
                dict(
                    seed=100 + j,
                    episode=j,
                    score=100 + j + d,
                    drops=25 + d,
                    ticks=500 + d,
                    number_removed=0,
                    first_cycle_success=False,
                )
                for j in range(8)
            ]
            for seed in [3, 11, 24]
        }

    a, b = population(0), population(20)
    rule = matrix()["selection"]
    result = crossed(a, b, rule, 52)
    assert (
        result["decision"] == "candidate"
        and result["median_ci"] == [20, 20]
        and not result["cycle_evidence"]
    )
    assert crossed(a, a, rule, 52)["decision"] == "inconclusive"
    assert crossed(b, a, rule, 52)["decision"] == "hold"
    b[3][0]["seed"] = 2000
    with pytest.raises(ValueError):
        crossed(a, b, rule, 52)
    del b[3]
    with pytest.raises(ValueError):
        crossed(a, b, rule, 52)


def test_noise_sensitivity_requires_same_frozen_policy_and_games(tmp_path):
    from experiment_runtime.paths import run_dir
    from perception.data.schemas import digest, write_json
    from planning.study_stats import compare_runs

    hashes = {}
    db = SimpleNamespace(
        root=tmp_path,
        job=lambda j: {"state": "succeeded"},
        request=lambda j: SimpleNamespace(seed={"trainer": 73}[j]),
        artifacts=lambda j: [
            dict(id=(j, f), hash=h) for (source, f), h in hashes.items() if source == j
        ],
        artifact=lambda a: dict(path=a[1]),
    )
    ids = ["clean", "sensor"]

    def seal(job, name, value):
        path = run_dir(job, tmp_path) / name
        path.parent.mkdir(exist_ok=True, parents=True)
        write_json(path, value)
        hashes[job, name] = digest(path)

    def sample(job, variant, actor="a1", rev="same", offset=0):
        study = resolve(matrix(), variant, "benchmark")
        e = study["experiment"]
        e["n"] = 4
        inputs = dict(
            checkpoint=dict(kind="actor", job="trainer", id=actor, hash="fixed")
        )
        if job == "sensor":
            inputs["dataset"] = dict(kind="noise-profile", hash="measured")
        seal(
            job,
            "manifest.json",
            dict(
                resolved=study,
                inputs=inputs,
                git=rev,
                lock_sha256="lock",
                request=dict(seed=study["seeds"]["val"], limits={"max_episodes": 4}),
                environment_sha256="env",
            ),
        )
        rows = [
            dict(
                seed=i + offset,
                score=20 + i + (20 if job == "sensor" else 0),
                decisions=3,
                drops=3,
                ticks=9,
                illegal=0,
                split="val",
                waits=[],
                latency_ms=[1],
                durations=[3],
                runtime_s=0.5,
                number_removed=0,
                termination_reason="gameover",
                cycles=[],
                max_tier=3,
                watermelon=False,
                model_version=actor,
            )
            for i in range(e["n"])
        ]
        seal(job, "scores.json", rows)

    sample("clean", "val100-a00")
    sample("sensor", "noisy100-a00")
    with pytest.raises(ValueError, match="incomparable"):
        compare_runs(db, ids, "val")

    def compare(jobs=ids, split="val"):
        return compare_runs(db, jobs, split, sensitivity=True)

    first, second = compare()
    assert (
        first["train_seed"] == 73 and first["cohort_seed"] == matrix()["seeds"]["val"]
    )
    assert second["noise_sha256"] == "measured"
    assert second["paired"]["decision"] == "diagnostic"
    assert second["paired"]["mean_diff"] == 20
    for split in ("test_locked", "stress"):
        with pytest.raises(ValueError):
            compare(split=split)
    with pytest.raises(ValueError):
        compare(ids[::-1])
    for change in (dict(actor="different"), dict(rev="different"), dict(offset=1)):
        sample("sensor", "noisy100-a00", **change)
        with pytest.raises(ValueError):
            compare()
    sample("sensor", "noisy100-s02")
    with pytest.raises(ValueError):
        compare()
    (run_dir("sensor", tmp_path) / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="unsealed"):
        compare()
