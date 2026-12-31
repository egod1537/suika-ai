"""Report existing PPO telemetry without invoking a policy or a simulator."""

import json
from types import SimpleNamespace

import pytest

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import fingerprint
from experiment_runtime.training_report import ledger, reconcile
from perception.data.schemas import digest
from scripts.mac_training_report import score_window, summarize, verify_games


def row(i, n, score):
    return dict(
        epoch=i,
        policy_version=i - 1,
        step=i,
        updates=1,
        decisions=i * 8,
        invalid=0,
        truncated=0,
        episodes=n,
        score_mean=score / n if n else None,
        score_sum=score,
        score_peak=score if n else None,
        top_games=0,
        noise_fraction=0.0,
        physics_ticks=17,
        histogram=[0] * 511 + [8],
        loss=1.0,
        actor_loss=-0.1,
        critic_loss=1.0,
        kl=0.1,
        entropy=0.2,
        grad_norm=0.5,
    )


def test_training_summary_checks_integrity_and_counts_completed_games_once():
    rows = [row(1, 1, 1400), row(2, 0, 0), row(3, 3, 2500)]
    result = dict(
        epochs=3,
        action_bins=512,
        search_calls=0,
        total_episodes=4,
        decisions=24,
        total_updates=3,
        step=3,
        errors=0,
        total_ticks=51,
        max_weight_delta=0.1,
        seconds=2,
        training_peak=2500,
        top_tier_games=0,
        total_completed_score=3900,
    )
    report = summarize(rows, result)
    assert report["all"] == dict(games=4, mean=975)
    assert report["last_30"] == report["all"] and report["bins_used"] == 1
    assert score_window(rows[1:2]) == dict(games=0, mean=None)
    old = [
        {
            k: v
            for k, v in r.items()
            if k not in ("score_sum", "score_peak", "top_games")
        }
        for r in rows
    ]
    legacy = summarize(
        old,
        {
            k: v
            for k, v in result.items()
            if k not in ("training_peak", "top_tier_games", "total_completed_score")
        },
    )
    assert legacy["all"] == report["all"] and legacy["top_games"] is None
    for change in (
        dict(policy_version=1),
        dict(score_sum=0),
        dict(histogram=[0] * 512),
        dict(loss=float("inf")),
        dict(updates=2),
        dict(noise_fraction=0.7),
        dict(top_games=1),
    ):
        with pytest.raises(ValueError):
            summarize([rows[0] | change, *rows[1:]], result)


def test_summary_only_exposes_verified_highlight_outcomes(tmp_path):
    path = tmp_path / "games.json"
    item = dict(
        first_step=3,
        last_step=4,
        actions=[29, 68],
        score=40,
        top_tier=False,
        seed=501,
        first_policy_version=0,
        last_policy_version=1,
    )
    saved = dict(
        format="ppo-training-games-v1",
        source="on-policy",
        action_mode="sample",
        job="j",
        identity={},
        horizon=3,
        games={"peak": item | {"sha256": digest_obj(item)}},
    )
    path.write_text(json.dumps(saved))
    report = dict(peak=40, top_games=0)
    assert verify_games(path, "j", report, {}) == {
        "peak": {"score": 40, "top": False, "length": 2}
    }
    saved["games"]["peak"]["actions"].pop()
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="checksum"):
        verify_games(path, "j", report, {})


def experiences():
    epoch = row(1, 1, 13) | dict(
        histogram=[0] * 511 + [7, 1, 0, 0, 0, 0],
        drops=7,
        waits=1,
        raw_score=22,
        cycle_events=1,
    )
    metrics = dict(
        epochs=1,
        action_bins=517,
        search_calls=0,
        total_episodes=1,
        decisions=8,
        total_updates=1,
        step=1,
        errors=0,
        total_ticks=17,
        max_weight_delta=0.1,
        seconds=1,
        training_peak=13,
        top_tier_games=0,
        total_completed_score=13,
        total_drops=7,
        total_waits=1,
        total_removals=1,
        params=100,
        samples_s=8,
        resumed=True,
        best_val=19,
        validation=dict(
            n=1,
            natural_n=1,
            epoch=1,
            illegal=0,
            mean_score=19,
            median_score=19,
            mean_drops=9,
        ),
    )
    first = dict(
        episode_id=0,
        cycle_id=0,
        slot=0,
        seed=123,
        policy_version=0,
        model_version=0,
        start_tick=0,
        end_tick=7,
        ticks=7,
        start_drop=0,
        end_drop=3,
        drops=3,
        start_decision=0,
        end_decision=4,
        decisions=4,
        status="success",
        score_delta=10,
    )
    second = first | dict(
        cycle_id=1,
        start_tick=7,
        end_tick=11,
        ticks=4,
        start_drop=3,
        end_drop=5,
        drops=2,
        start_decision=4,
        end_decision=6,
        decisions=2,
        status="gameover",
        score_delta=3,
    )
    other = first | dict(
        episode_id=1,
        slot=1,
        seed=222,
        start_kind="mid",
        start_tick=85,
        end_tick=91,
        ticks=6,
        start_drop=30,
        end_drop=32,
        drops=2,
        end_decision=2,
        decisions=2,
        status="censored",
        score_delta=9,
    )
    return (
        [epoch],
        metrics,
        [first, second],
        [other],
        dict(drop_positions=512, hold_mode="drop_wait"),
    )


def test_ledger_counts_real_drops_and_keeps_post_removal_time():
    rows, metrics, cycles, partial, env = experiences()
    assert reconcile(rows, metrics, cycles, partial, env) == dict(
        complete=1,
        ordinary_games=1,
        restored_games=0,
        earned_score=22,
        partial=1,
        truncated=0,
        bins_used=1,
    )
    with pytest.raises(ValueError, match="action contract"):
        summarize(rows, metrics)
    with pytest.raises(ValueError, match="distribution"):
        reconcile([rows[0] | dict(drops=8, waits=0)], metrics, cycles, partial, env)
    for bad in (
        dict(episode_id=4),
        dict(cycle_id=0),
        dict(slot=1),
        dict(policy_version=1),
        dict(start_tick=6, end_tick=10),
        dict(start_decision=4, end_decision=7),
        dict(score_delta=13),
    ):
        with pytest.raises(ValueError):
            reconcile(rows, metrics, [cycles[0], cycles[1] | bad], partial, env)
    with pytest.raises(ValueError):
        reconcile(rows, metrics, cycles, partial * 2, env)
    with pytest.raises(ValueError):
        reconcile(rows, metrics, cycles, [], env)


def test_ledger_checks_all_hashes_without_loading_checkpoints(tmp_path):
    rows, r, cycles, partial, env = experiences()
    j = "j1234123412341234"
    p = tmp_path / "runs" / j
    p.mkdir(parents=True)
    q = SimpleNamespace(
        seed=41,
        job_type="rl_train",
        config_id="nm-t01-smoke",
        git_commit="d" * 40,
        model_dump=lambda **kw: dict(depends_on=[]),
    )
    db = SimpleNamespace(
        root=tmp_path, request=lambda _: q, job=lambda _: dict(state="succeeded")
    )
    files = {}

    def put(kind, data):
        f = p / kind
        f.write_text(data, encoding="utf-8")
        files[kind] = dict(kind=kind, id=kind, hash=digest(f), path=kind, job=j)

    db.artifacts = lambda _: list(files.values())
    db.artifact = files.__getitem__
    for kind in ("actor", "best", "latest", "search-model"):
        put(kind, "not a serialized model")
    r["actor_sha256"] = files["actor"]["hash"]
    put(
        "result",
        json.dumps(
            dict(
                result=r,
                commit=q.git_commit,
                config_id=q.config_id,
                job_id=j,
                elapsed=2,
            )
        ),
    )
    put("scores", json.dumps([dict(model_version=j + "-1", episode=0, split="val")]))
    put("censored", json.dumps(partial))
    put("cycles", "".join(json.dumps(x) + "\n" for x in cycles))
    put("metrics", json.dumps(rows[0]) + "\n")
    for budget in (8, 16):
        spec = dict(kind="ppo", split="val", budget=budget, val_games=1)
        put(
            "manifest",
            json.dumps(
                dict(
                    fingerprint=fingerprint(q),
                    request=q.model_dump(),
                    git=q.git_commit,
                    resolved=dict(experiment=spec, env=env),
                )
            ),
        )
        assert ledger(db, [j])[0]["valid"] == (budget == 8)
    with pytest.raises(ValueError, match="distinct"):
        ledger(db, [j, j])
    for k in files:
        path = p / k
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError):
            ledger(db, [j])
        path.write_bytes(original)
    put("metrics", json.dumps(rows[0]))
    with pytest.raises(ValueError, match="incomplete training journal"):
        ledger(db, [j])


def test_archived_c1_tail_requires_a_unique_sealed_start():
    from experiment_runtime.training_report import verify_starts

    s = dict(model=dict(curriculum="C1"))
    tail = experiences()[3][0]
    prior = {k: v for k, v in tail.items() if k != "start_kind"}
    item = dict(seed=222, tick=85, turn=30, kind="mid")
    assert verify_starts(s, [prior], dict(items=[item])) == ([tail], 1)
    assert "start_kind" not in prior
    assert verify_starts(s, [tail], dict(items=[item])) == ([tail], 0)
    for items in (
        [],
        [item, item],
        [item | dict(turn=40)],
        [item | dict(seed=777)],
        [item | dict(tick=86)],
    ):
        with pytest.raises(ValueError):
            verify_starts(s, [prior], dict(items=items))
    with pytest.raises(ValueError):
        verify_starts(s, [tail], dict(items=[item | dict(kind="near")]))
    with pytest.raises(ValueError):
        verify_starts(dict(model=dict(curriculum="C2")), [prior], dict(items=[item]))
