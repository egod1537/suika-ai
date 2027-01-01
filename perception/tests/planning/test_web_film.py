from copy import deepcopy

import pytest

from planning.web_film import select_episode


def test_full_episode_only():
    def complete(n):
        return dict(
            terminal=True,
            error=False,
            score=n,
            length=2,
            commands=[dict(tick=0), dict(tick=48)],
        )

    source = dict(
        format="web-actions-v1",
        episodes=[complete(1400), complete(900), complete(1150)],
    )
    assert select_episode(source, "high")[0] == 0
    assert select_episode(source, "typical")[0] == 2
    with pytest.raises(ValueError):
        select_episode(source, "clip")
    for changes in (
        {"terminal": False},
        {"error": True},
        {"length": 3},
        {"commands": [dict(tick=18), dict(tick=48)]},
    ):
        altered = deepcopy(source)
        altered["episodes"][2].update(changes)
        with pytest.raises(ValueError):
            select_episode(altered, "typical")


def test_preview_keeps_original_index_and_requires_an_intact_finished_game():
    failed = dict(terminal=False, error=True, score=2200, commands=[], length=0)
    complete = dict(
        terminal=True, error=False, score=1802, commands=[dict(tick=0)], length=1
    )
    data = dict(
        format="web-actions-v1", episodes=[failed, complete, dict(complete, score=1000)]
    )
    assert select_episode(data, "preview") == (1, complete)
    with pytest.raises(ValueError):
        select_episode(data, "high")
    for episodes in (
        [failed],
        [dict(complete, error=True)],
        [dict(complete, length=2)],
        [dict(complete, commands=[dict(tick=1)])],
    ):
        with pytest.raises(ValueError):
            select_episode(dict(data, episodes=episodes), "preview")


def test_study_validation_identity_and_scope(tmp_path):
    import json
    from types import SimpleNamespace

    from planning.study_film import select_validation, validation_replay

    job = "j1234567890ab1234"
    r = dict(
        model_version=job + "-17",
        episode=0,
        split="val",
        termination_reason="gameover",
        illegal=0,
        drops=2,
        decisions=3,
        ticks=100,
        actions=[0, 514, 511],
        durations=[47, 13, 40],
        score=1200,
    )
    assert select_validation([r, dict(r, episode=1, score=1330)], job)["episode"] == 1
    for change in (
        dict(split="test_locked"),
        dict(termination_reason="drop_limit"),
        dict(illegal=1),
        dict(actions=[511, 514, 517]),
        dict(ticks=99),
        dict(drops=3),
        dict(model_version="other-17"),
    ):
        with pytest.raises(ValueError):
            select_validation([r | change], job)
    (tmp_path / "inputs.json").write_text(
        json.dumps(dict(checkpoint=dict(job=job), dataset=dict(job="other")))
    )
    with pytest.raises(ValueError, match="same producer"):
        validation_replay(SimpleNamespace(path=tmp_path))
    with pytest.raises(ValueError):
        select_episode(dict(format="study-validation-v1", episodes=[r]), "high")


@pytest.mark.parametrize("waits", [False, True])
def test_study_untouched_to_gameover_replay(monkeypatch, waits):
    sim = pytest.importorskip("merge_sim")
    from types import SimpleNamespace

    from planning import study_film as film

    env = sim.Simulator(film.STUDY)
    env.reset(81)
    actions, durations = [], []
    while not env.is_finished() and len(actions) < 600:
        wait = waits and len(actions) % 2
        a = 513 if wait else 255
        cmd = (
            dict(wait_ticks=5)
            if wait
            else dict(drop_bin=a, hold_ticks=0 if waits else 16)
        )
        *_, info = env.step_classic_interval(**cmd)
        actions.append(a)
        durations.append(info["physics_ticks"])
    assert env.is_finished()
    actor = SimpleNamespace(
        spec=SimpleNamespace(
            max_waits=2, wait_ticks=(3, 5, 13, 25, 50), hold_ticks=0 if waits else 16
        )
    )
    row = dict(
        seed=81,
        decisions=len(actions),
        drops=actions.count(255),
        score=env.score,
        ticks=sum(durations),
        actions=actions,
        durations=durations,
        model_version="test-1",
    )
    it = iter(actions)
    monkeypatch.setattr(film, "decision", lambda *a, **kw: [next(it)])
    out = film.verify(actor, row, lambda: False)
    assert out["commands"][0]["tick"] == 0 and out["terminal"]
    assert out["length"] == row["drops"] and out["game_ticks"] == row["ticks"]
    it = iter([42])
    with pytest.raises(ValueError, match="actor action changed"):
        film.verify(actor, row, lambda: False)
