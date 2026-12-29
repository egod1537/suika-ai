import pytest

from perception.data.dataset import WindowDataset
from perception.data.split import split_episodes


def test_transitive_provenance():
    eps = [dict(episode_id=str(i), seed=i) for i in range(15)]
    eps[0]["seed"] = eps[1]["seed"]
    eps[1]["session"] = eps[2]["session"] = "recording"
    eps[2]["branch_root"] = eps[3]["branch_root"] = "branch"
    eps[3]["replay"] = eps[4]["replay"] = "replay"
    splits = split_episodes(eps)
    assert any(set(map(str, range(5))) <= set(fold) for fold in splits.values())
    assert sum(map(len, splits.values())) == len(eps)


def test_lazy_cross_shard_windows_and_split(dataset):
    ids = []
    for key in ("train", "val", "test"):
        ds = WindowDataset(dataset, key, (72, 100))
        ids.append({ep["seed"] for ep in ds.episodes})
        for i in range(len(ds)):
            meta = [v[1] for v in ds.raw(i)]
            assert len({m["episode_id"] for m in meta}) == 1
            assert [m["tick"] - meta[-1]["tick"] for m in meta] == [-12, -8, -4, 0]
            assert all(m["tick"] == m["label_tick"] for m in meta)
            assert len(ds.cache) <= 2
    assert not (ids[0] & ids[1] or ids[1] & ids[2] or ids[0] & ids[2])


def test_corruption_detected(dataset, tmp_path):
    import shutil

    clone = tmp_path / "bad"
    shutil.copytree(dataset, clone)
    ds = WindowDataset(clone, "train", (72, 100))
    shard = clone / ds.episodes[0]["shards"][0][0]
    with shard.open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        ds[0]
