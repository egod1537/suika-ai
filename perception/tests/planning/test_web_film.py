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
