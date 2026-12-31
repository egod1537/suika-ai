"""Training histories may add a supplemental training cohort, never a new test split."""

from types import SimpleNamespace

import pytest

from experiment_runtime.contracts import digest_obj
from experiment_runtime.profiles import RECIPES, input_kinds
from experiment_runtime.studies import matrix, resolve
from perception.data.rare import clips, rare_fold, replay_tasks
from perception.data.validate import tasks


def reference(seed):
    return dict(
        seed=seed, trajectory=digest_obj([seed]), source="f" * 64, split=rare_fold(seed)
    )


def test_whole_game_splits_and_budget():
    rows = [reference(x) for x in (1, 2, 3, 2**64 - 1)]
    jobs = tasks(48, 12, 7, replays=rows)
    assert {r["split"] for r in jobs} == {"train", "val"}
    for x, y in zip(rows, jobs, strict=True):
        assert x["split"] == y["split"] and x["seed"] == y["seed"]
    for bad in (
        rows[:1] * 4,
        [rows[0] | dict(split="test"), *rows[1:]],
        [rows[0] | dict(trajectory=rows[1]["trajectory"]), *rows[1:]],
        [reference(2**64), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            replay_tasks(bad, 12, 48)
    with pytest.raises(ValueError):
        tasks(48, 12, 7, test_only=True, replays=rows)
    with pytest.raises(ValueError):
        replay_tasks(rows, 12, 49)


def test_replay_clips_only_after_public_release():
    plan = SimpleNamespace(terminal=True, boundaries=list(range(40, 441, 40)))
    got = clips(plan, [150, 275], 6, 2)
    assert got[0][-1] == 160 and got[-1][-1] == 400
    assert all(
        r[-1] % 40 == 0 and r == list(range(r[-1] - 6, r[-1] + 1, 2)) for r in got
    )
    assert sum(r[-1] >= 275 for r in got) == 4
    assert len({t for r in clips(plan, [397, 421], 6, 2) for t in r}) == 24
    with pytest.raises(ValueError):
        clips(plan, [275, 150], 6, 2)
    plan.terminal = False
    with pytest.raises(ValueError):
        clips(plan, [150, 275], 6, 2)


def test_only_stochastic_complete_and_pinned_actions():
    from experiment_runtime.rare import extract_game

    q = SimpleNamespace(
        job_type="rl_train",
        job_id="j01",
        config_hash="hash",
        seed=41,
        git_commit="abc",
        dataset_id=None,
        checkpoint_id=None,
    )
    spec = dict(actions=512, hold_ticks=16, config_hash="profile")
    row = dict(
        actions=[3, 511],
        seed=4,
        score=15,
        top_tier=True,
        first_step=7,
        last_step=8,
        first_policy_version=0,
        last_policy_version=1,
    )
    ref = dict(
        selection="first_top",
        hash="0" * 64,
        trajectory=digest_obj(row),
        split=rare_fold(4),
    )
    identity = dict(
        algorithm="ppo",
        git=q.git_commit,
        seed=41,
        configuration=q.config_hash,
        spec=spec,
    )
    record = dict(
        format="ppo-training-games-v1",
        source="on-policy",
        action_mode="sample",
        job=q.job_id,
        identity=identity,
        games=dict(first_top=row | dict(sha256=digest_obj(row))),
    )

    def take():
        return extract_game(record, q, ref, "profile")

    assert take()["actions"] == [3, 511]
    for k, v in (("source", "test"), ("action_mode", "argmax")):
        previous = record[k]
        record[k] = v
        with pytest.raises(ValueError):
            take()
        record[k] = previous
    spec["wait_ticks"] = [5]
    with pytest.raises(ValueError):
        take()
    spec.pop("wait_ticks")
    for updates in (
        dict(actions=[3, 512]),
        dict(actions=[False, 1]),
        dict(top_tier=False),
        dict(actions=[4]),
        dict(first_policy_version=3),
    ):
        changed = row | updates
        ref["trajectory"] = digest_obj(changed)
        record["games"]["first_top"] = changed | dict(sha256=digest_obj(changed))
        with pytest.raises(ValueError):
            take()
    record["games"]["first_top"] = row | dict(sha256=digest_obj(row))
    with pytest.raises(ValueError):
        take()


def test_only_checked_in_predeclared_cohort():
    m = matrix()
    e = resolve(m, "rare-check", "benchmark")["experiment"]
    assert e["kind"] == "rare" and e["n"] == 2
    assert input_kinds(RECIPES["nm-rare-check"]) == {"dataset": "vision-dataset"}
    for key, value in (
        ("workers", 2),
        ("per", 25),
        ("split", "test_locked"),
        ("sources", e["sources"][:1] * 2),
    ):
        with pytest.raises(ValueError):
            resolve(
                m
                | {
                    "measurements": {
                        "rare-check": m["measurements"]["rare-check"] | {key: value}
                    }
                },
                "rare-check",
                "benchmark",
            )
