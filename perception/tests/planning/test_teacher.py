import numpy as np
import pytest

from perception.data.schemas import write_json
from planning.search import Options, choose, search
from planning.state import FEATURES, SCHEMA, Profile, environment
from planning.teacher_data import (
    FORMAT,
    Episode,
    SearchDataset,
    checked_path,
    partition,
    validate,
    visit_targets,
)


def test_visits_mask_and_uncertainty():
    legal = np.array([True, False, True, True])
    row = dict(
        completed=4,
        visits=[1, 0, 3, 0],
        total=[2, 0, 12, 0],
        square=[4, 0, 56, 0],
        prior=[0.4, 0, 0.3, 0.3],
    )
    targets = visit_targets(row, legal, 1.0)
    assert np.allclose(targets["pi"], [0.25, 0, 0.75, 0])
    assert np.allclose(targets["relative"], [-1.0, 0.0, 1.0, 0.0])
    assert np.allclose(targets["variance"], [0.0, 0.0, 8 / 3, 0.0])
    assert not targets["observed"][3]
    for bad in ([1, 1, 2, 0], [0, 0, 0, 0], [2, 0, 2.5, 0], [-1, 0, 5, 0]):
        with pytest.raises(ValueError):
            visit_targets(row | dict(visits=bad), legal, 1.0)


@pytest.mark.parametrize("truncated", [True, False])
def test_episode_contract(tmp_path, truncated):
    pytest.importorskip("merge_sim")
    env = environment()
    p = Profile.of(env)
    ob, _ = env.reset(105)
    root = search(
        env, p, Options(simulations=4, width=2, horizon=2, common_random=True), 22
    )
    a = choose(root)
    writer = Episode(p, dict(tau=0.6))
    with pytest.raises(ValueError):
        writer.append(ob | dict(seed=123), root, a, 0, 2, False, False)
    writer.append(ob, root, a, 0, 2, False, False)
    writer.append(ob, root, a, 2, 4, not truncated, truncated)
    (tmp_path / "shards").mkdir()
    row = dict(
        seed=50,
        episode=0,
        terminal=not truncated,
        truncated=truncated,
        reason="limit" if truncated else "danger",
        score=6,
        error=False,
    )
    item = writer.seal(tmp_path, row)
    path = tmp_path / "manifest.json"
    m = dict(
        format=FORMAT,
        schema=SCHEMA,
        config_hash=p.config_hash,
        fields=list(FEATURES),
        splits={"train": 1},
        decisions={"train": 2},
        shards=[item | dict(offset=0)],
    )
    write_json(path, m)
    d = SearchDataset(path, p, "train").load(0)
    assert np.array_equal(d["return_valid"], [not truncated] * 2)
    assert np.array_equal(
        d["remaining_return"], [0.0, 0.0] if truncated else [6.0, 4.0]
    )
    assert d["selected"].tolist() == [a, a] and np.array_equal(
        d["objects"][0], ob["objects"]
    )
    with pytest.raises(ValueError):
        validate(d | dict(internal=np.array([2, 5])), p)
    with pytest.raises(ValueError):
        validate(d | dict(pi=d["pi"] * 0), p)
    with pytest.raises(ValueError):
        validate(d | dict(return_valid=~d["return_valid"]), p)
    write_json(path, m | dict(shards=m["shards"] * 2))
    with pytest.raises(ValueError):
        SearchDataset(path, p, "train")
    fp = checked_path(tmp_path, item)
    fp.write_bytes(fp.read_bytes() + b"!")
    with pytest.raises(ValueError):
        checked_path(tmp_path, item)
    assert [partition(i) for i in range(10)] == ["train"] * 8 + ["validation", "test"]
