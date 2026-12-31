"""Curriculum control reads only terminal, ordinary training progress."""

from dataclasses import asdict

import numpy as np
import pytest

from experiment_runtime.contracts import Selection, digest_obj
from experiment_runtime.profiles import plan
from experiment_runtime.studies import CLASSIC, matrix, resolve
from perception.data.schemas import digest, write_json
from planning.curriculum import AdaptiveStarts
from planning.rollout import Worlds, spec_for


def adaptive(has_mid=True):
    cfg = matrix()
    return AdaptiveStarts(cfg["adaptive_curriculum"], cfg["model"]["mixture"], has_mid)


def test_progress_is_bounded_reversible_and_stable_across_resume():
    a = adaptive()

    def games(n, drops):
        return [(9999, drops, False)] * n

    a.observe(games(63, 100), 3)
    assert a.mixture == [1, 0, 0]
    a.observe(games(1, 100), 4)
    assert a.mixture == [0.8, 0.2, 0]
    a.observe(games(31, 162), 8)
    b = adaptive()
    b.restore(a.state())
    for p in [a, b]:
        assert p.level == 1
        p.observe(games(1, 160), 10)
        assert p.level == 2 and p.mixture == [0.7, 0.15, 0.15]
        p.observe(games(32, 90), 12)
        assert p.level == 0 and len(p.window) == 64
        assert [r["policy_version"] for r in p.history] == [4, 10, 12]
    assert a.state() == b.state()
    with pytest.raises(ValueError, match="incompatible"):
        adaptive(False).restore(a.state())


def test_only_same_training_source_and_known_schedule():
    cfg = matrix()
    item = cfg["adaptive_curriculum"]
    s = Selection(
        config_id="nm-c02-pilot", dataset_id=item["dataset"], idempotency_key="example"
    )
    assert plan(s, "cli", "a" * 40, "test").dataset_id == item["dataset"]
    with pytest.raises(ValueError, match="fixed curriculum"):
        plan(
            s.model_copy(update={"dataset_id": "a" + "1" * 24}), "cli", "a" * 40, "test"
        )
    item["mid_mix"] = [0.2, 0.8, 0]
    with pytest.raises(ValueError, match="adaptive"):
        resolve(cfg, "c02", "smoke")


def test_actual_restore_never_pays_old_points_or_counts_a_restored_start(tmp_path):
    import merge_sim

    study = resolve(matrix(), "c02", "smoke")
    study["ppo"]["envs"] = 1
    study["model"]["mid_turns"] = [12]
    spec = spec_for("surface")
    env = merge_sim.Simulator(CLASSIC)
    env.reset(14332)
    acts = []
    for _ in range(1000):
        acts.append(256)
        _, _, term, trunc, info = env.step_classic_interval(drop_bin=256, hold_ticks=16)
        if term:
            break
    assert term and not trunc and len(acts) > 12
    row = dict(actions=acts, seed=14332, score=info["score"])
    job = "j" + "d" * 16
    data = dict(
        format="ppo-training-games-v1",
        source="on-policy",
        action_mode="sample",
        job=job,
        identity=dict(seed=41, spec=asdict(spec)),
        games=dict(peak=row | dict(sha256=digest_obj(row))),
    )
    path = tmp_path / "game.json"
    write_json(path, data)
    study["experiment"]["adaptive"].update(training=job, source=digest(path))

    def worlds(state=None):
        return Worlds(1, 1, 41, state, spec=spec, study=study, starts=path)

    w = worlds()
    a = w.curriculum.adaptive
    a.observe([(1000, 107, False)] * 64, 10)
    for j in range(100):
        w.episodes[0] = j
        w.curriculum.reset(w, [0])
        if w.curriculum.prefix(0):
            break
    assert w.curriculum.prefix(0)["kind"] == "mid"
    assert w.scores[0] > 0
    other = worlds(w.state())
    assert other.env.state_hashes() == w.env.state_hashes()
    for game in [w, other]:
        old = game.scores[0]
        accrued = 0
        for _ in range(1000):
            reward, done, _, _, details, ended = game.advance(
                np.asarray([256]), version=11
            )
            accrued += reward[0]
            if done[0]:
                break
        assert done[0] and not ended and game.curriculum.adaptive.total == 64
        assert accrued == details[0]["score"] - old
        assert game.accounting.boundaries[-1]["left_censored"]
    assert other.env.state_hashes() == w.env.state_hashes()
