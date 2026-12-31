"""Report existing PPO telemetry without invoking a policy or a simulator."""

import json

import pytest

from experiment_runtime.contracts import digest_obj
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
