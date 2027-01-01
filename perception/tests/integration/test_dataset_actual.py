import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from perception.data import parallel
from perception.data.dataset import WindowDataset
from perception.data.schemas import digest
from perception.data.shards import atomic_json
from perception.data.validate import check_labels, validate

pytest.importorskip("merge_sim")
ROOT = Path(__file__).resolve().parents[2]


def config(root):
    c = yaml.safe_load((ROOT / "configs/dataset_actual.yaml").read_bytes())
    c["simulator"] = str(ROOT.parent / "configs/steam-classic.json")
    c.update(out=str(root), windows_per_episode=4, board_size=[128, 192])
    return c


@pytest.fixture(scope="module")
def actual(tmp_path_factory):
    root = tmp_path_factory.mktemp("capture") / "a"
    result = parallel.generate_parallel(config(root), 40, 2)
    assert result["splits"] == dict(train=32, val=4, test=4)
    return root


def test_reproducible_snapshot_and_loader(actual, tmp_path):
    out = tmp_path / "another"
    rep = parallel.generate_parallel(config(out), 40, 1)
    assert rep["hash"] == validate(actual)["hash"]
    with pytest.raises(FileExistsError):
        parallel.generate_parallel(config(actual), 40, 1, True)
    c = config(tmp_path / "mm")
    c["storage"] = "mmap"
    parallel.generate_parallel(c, 40, 3)
    a = WindowDataset(actual, "train", (128, 192))
    b = WindowDataset(actual, "train", (128, 192), cache_root=tmp_path / "cache")
    streaming = WindowDataset(
        actual, "train", (128, 192), cache_root=tmp_path / "cache", bounded=True
    )
    m = WindowDataset(c["out"], "train", (128, 192))
    for i in (0, 7, 15, len(a) - 1):
        x, y = a[i]
        for ds in (b, m, streaming):
            x2, y2 = ds[i]
            for k, v in x.items():
                torch.testing.assert_close(v, x2[k], atol=0, rtol=0)
            assert torch.equal(y["heatmap"], y2["heatmap"])
        assert set(x) == {"board", "ui", "dt", "temporal_valid_mask"}
        np.testing.assert_allclose(x["dt"], [-0.12, -0.08, -0.04, 0], atol=1e-7)
    assert len(a.cache) <= 2


def test_partial_and_resume_only_under_owned_stage(tmp_path, monkeypatch):
    out = tmp_path / "data"
    c = config(out)

    def interrupt(*args):
        raise InterruptedError()

    with monkeypatch.context() as mp:
        mp.setattr(parallel, "finalize", interrupt)
        with pytest.raises(InterruptedError):
            parallel.generate_parallel(c, 8, 2)
    assert not out.exists()
    stage = tmp_path / ".data.building" / "payload" / "shards"
    good = stage / "ep0000000.npz"
    old = good.stat().st_mtime_ns
    data = stage / "ep0000001.npz"
    data.write_bytes(b"torn write")
    data.with_suffix(".npz.partial").write_bytes(b"old partial")
    other = tmp_path / "unrelated.partial"
    other.write_text("keep")
    with pytest.raises(ValueError, match="incompatible"):
        parallel.generate_parallel(c | {"seed": 333}, 8, 2, True)
    result = parallel.generate_parallel(c, 8, 1, True)
    assert result["recovered"] == 1 and other.read_text() == "keep"
    assert (out / "shards" / good.name).stat().st_mtime_ns == old
    assert not list(out.rglob("*.partial"))
    (out / "shards" / good.name).write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        validate(out)


def test_invalid_clock_masks_and_duplicate_seed(actual, tmp_path):
    import shutil

    ds = WindowDataset(actual, "train", (128, 192))
    ep = ds.episodes[0]
    labels = json.loads((actual / ep["labels"]).read_bytes())
    for name, value in (
        ("timestamp", float("nan")),
        ("label_tick", -1),
        ("frame_index", 8),
    ):
        rows = copy.deepcopy(labels)
        rows[0][name] = value
        with pytest.raises(ValueError, match="clock"):
            check_labels(rows, ep, ds.profile, 2, Counter(), Counter(), Counter())
    labels[0]["ui"]["valid"]["score"] = False
    with pytest.raises(ValueError, match="validity"):
        check_labels(labels, ep, ds.profile, 2, Counter(), Counter(), Counter())
    root = tmp_path / "corrupt"
    shutil.copytree(actual, root)
    eps = root / "episodes.jsonl"
    rows = [json.loads(line) for line in eps.read_bytes().splitlines()]
    rows[1]["seed"] = rows[0]["seed"]
    eps.write_text("\n".join(json.dumps(r) for r in rows))
    meta = ds.manifest
    meta["checksums"][eps.name] = digest(eps)
    atomic_json(root / "manifest.json", meta)
    (root / "SEALED").write_text(digest(root / "manifest.json"))
    with pytest.raises(ValueError, match="duplicate seed"):
        validate(root)


def test_receive_requires_checksums_before_publication(actual, tmp_path):
    import shutil

    from scripts.sync_dataset import receive, revision

    sha = digest(actual / "manifest.json")
    args = (actual.name, sha, revision(), 4 * 1024**2)
    assert not receive(*args, root=tmp_path)["published"]
    pending = tmp_path / "incoming" / sha
    shutil.copytree(actual, pending, dirs_exist_ok=True)
    extra = pending / "partial"
    extra.touch()
    with pytest.raises(ValueError, match="staging"):
        receive(*args, True, root=tmp_path)
    assert not (tmp_path / "data" / actual.name).exists()
    extra.unlink()
    data = receive(*args, True, root=tmp_path)
    assert data["result"]["hash"] == sha
    assert receive(*args, root=tmp_path)["published"]
    with pytest.raises(ValueError, match="invalid"):
        receive("../outside", sha, revision(), 0, root=tmp_path)
    with pytest.raises(RuntimeError, match="revision"):
        receive("snapshot", sha, "wrong", 0, root=tmp_path)
