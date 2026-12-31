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
