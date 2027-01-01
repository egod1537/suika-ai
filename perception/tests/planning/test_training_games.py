"""Training highlights are private sampled histories, never actor inputs."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from experiment_runtime.contracts import digest_obj
from planning.highlights import TrainingGames
from planning.rollout import Worlds, environment_for, spec_for


def test_training_highlights_keep_early_top_then_higher_game(tmp_path):
    games = TrainingGames()
    games.turn = 3
    start = [511, 125, 23]
    games.finish(0, 0, 922, start, 1550, True)
    start[0] = 0
    checkpoint = games.state()
    games.turn += 1
    games.finish(1, 0, 10, [1, 2, 10, 32], 1550, True)
    assert checkpoint["selected"]["first_top"]["actions"][0] == 511
    assert games.selected["best_top"]["seed"] == 922
    games.restore(checkpoint)
    games.turn += 4
    games.finish(0, 1, 991, [20, 32, 99, 30], 2322, True)
    games.finish(1, 0, 12, [8] * 7, 2415, False)
    assert set(games.selected) == {"peak", "first_top", "best_top"}
    assert games.selected["first_top"]["seed"] == 922
    assert games.selected["best_top"]["score"] == 2322
    assert games.selected["peak"]["score"] == 2415
    calls = []
    ctx = SimpleNamespace(
        req=SimpleNamespace(job_id="test"),
        path=tmp_path,
        options={"envs": 2},
        output=lambda kind, file: calls.append((kind, file)),
    )
    spec = asdict(spec_for("surface"))
    totals = dict(training_peak=2415, top_tier_games=2, decisions=14)
    games.export(ctx, {"spec": spec}, 4, totals)
    assert calls == [("training-games", "training-games.json")]
    obj = json.loads((tmp_path / "training-games.json").read_text())
    assert obj["source"] == "on-policy" and obj["action_mode"] == "sample"
    item = obj["games"]["best_top"]
    assert item["first_policy_version"] == 0 and item["last_policy_version"] == 1
    assert item.pop("sha256") == digest_obj(item)
    with pytest.raises(ValueError, match="outcome mismatch"):
        games.export(ctx, {"spec": spec}, 4, totals | {"training_peak": 100})
    games.selected["peak"]["actions"].pop()
    with pytest.raises(ValueError, match="incomplete training game"):
        games.export(ctx, {"spec": spec}, 4, totals)


def test_real_training_history_roundtrips_from_initial_seed():
    spec = spec_for("surface")
    worlds = Worlds(2, 1, 501, spec=spec)
    for t in range(500):
        worlds.advance(np.array([256, t % 512]))
        if "peak" in worlds.games.selected:
            break
    row = worlds.games.selected["peak"]
    expected = worlds.state()
    restored = Worlds(2, 1, 501, expected, spec=spec)
    assert restored.state() == expected
    assert not any(k in worlds.obs for k in ("games", "actions", "seed"))
    env, _ = environment_for("surface")
    env.reset(row["seed"])
    top = False
    for i, action in enumerate(row["actions"]):
        _, _, term, trunc, info = env.step_classic(action, spec.hold_ticks)
        top |= any(m["result_type"] == spec.types - 1 for m in info["merge_events"])
        assert term == (i + 1 == len(row["actions"]))
        assert not trunc and not info["error"]
    assert info["score"] == row["score"] and top == row["top_tier"]
