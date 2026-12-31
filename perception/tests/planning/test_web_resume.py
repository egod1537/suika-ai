from copy import deepcopy
from types import SimpleNamespace

import pytest

from perception.data.schemas import digest, write_json
from planning.state import seed_for
from planning.web_resume import commit_game, restore, validate_pair


def checkpoint(tmp_path):
    c = SimpleNamespace(
        path=tmp_path,
        iteration=2,
        options=dict(suite="web-validation", offset=20),
        req=SimpleNamespace(limits=SimpleNamespace(max_episodes=2), seed=28131),
    )

    def save(stage, data):
        c.resume = dict(stage=stage, data=data)

    c.checkpoint = save
    gt = [
        dict(episode=i, seed=seed_for("game", "web-validation", 28131, 20 + i))
        for i in range(2)
    ]
    ref = tmp_path / "gt.json"
    write_json(ref, gt)
    save("web_rgb", dict(next=0, reference=digest(ref), episodes=[]))
    return c, gt


def game(ref):
    return dict(
        ref,
        length=2,
        actions=[0, 511],
        commands=[dict(tick=0, action=0), dict(tick=45, action=511)],
    )


def test_resume_keeps_verified_prefix_and_isolates_uncommitted_tail(tmp_path):
    c, gt = checkpoint(tmp_path)
    old = c.resume["data"]["reference"]
    assert restore(c) == (gt, [], [])
    prefix = commit_game(c, game(gt[0]), gt[0], [], old)
    uncommitted = tmp_path / "rgb-0001.json"
    uncommitted.write_bytes(b"partial")
    assert restore(c) == (gt, [game(gt[0])], prefix)
    new = commit_game(c, game(gt[1]), gt[1], prefix, old)
    assert (tmp_path / "rgb-0001.uncommitted-2.json").read_bytes() == b"partial"
    assert new != prefix and restore(c) == (gt, list(map(game, gt)), new)


@pytest.mark.parametrize("name", ["gt.json", "rgb-0000.json"])
def test_resuming_never_trusts_an_edited_game(tmp_path, name):
    c, gt = checkpoint(tmp_path)
    commit_game(c, game(gt[0]), gt[0], [], c.resume["data"]["reference"])
    (tmp_path / name).write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed game"):
        restore(c)


def test_checkpoint_rejects_cross_cohort_and_bad_actions(tmp_path):
    c, gt = checkpoint(tmp_path)
    c.options["offset"] = 0
    with pytest.raises(ValueError, match="reference"):
        restore(c)
    c.options["offset"] = 20
    c.resume["data"]["next"] = 1
    with pytest.raises(ValueError, match="checkpoint"):
        restore(c)
    row = game(gt[0])
    for invalid in (
        dict(row, seed=0),
        dict(row, actions=[0, 500]),
        dict(row, length=3),
    ):
        with pytest.raises(ValueError):
            validate_pair(invalid, gt[0], 0)
    for index, tick in ((0, 1), (1, 0)):
        invalid = deepcopy(row)
        invalid["commands"][index]["tick"] = tick
        with pytest.raises(ValueError, match="commands"):
            validate_pair(invalid, gt[0], 0)
