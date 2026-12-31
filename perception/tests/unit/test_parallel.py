import json
import os
import time

import pytest

from perception.data.parallel import disk_budget, run_pool
from perception.data.validate import tasks
from perception.locking import exclusive


def scripted(pipe, settings, root, identity):
    while (task := pipe.recv()) is not None:
        path = root / f"seen-{task['index']}"
        if not path.exists():
            path.write_text(str(task["seed"]))
            if task["index"] == 0:
                os._exit(7)
        assert int(path.read_text()) == task["seed"]
        pipe.send(("ready", 10))
        assert pipe.recv() == "write"
        time.sleep(0.12)
        pipe.send(("done", {"test": 1.0}))


def crash(pipe, settings, root, identity):
    pipe.recv()
    os._exit(9)


def stalled(pipe, settings, root, identity):
    pipe.recv()
    time.sleep(4)


def test_backpressure_crash_retries_stable_seed(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    jobs = tasks(8, 1, 873)
    result = run_pool(
        dict(lease_seconds=15, min_free_gib=20), root, "unit", jobs, 4, target=scripted
    )
    assert result["completed"] == 8 and result["failures"] == 1
    assert result["peak_active"] <= 4 and result["peak_writing"] <= 2
    assert result["peak_waiting"] >= 1
    assert len((tmp_path / "errors.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("target,lease", [(crash, 15), (stalled, 0.15)])
def test_lease_and_retry_limit(tmp_path, target, lease):
    with pytest.raises(RuntimeError, match="3 attempts"):
        run_pool(
            dict(lease_seconds=lease, min_free_gib=20),
            tmp_path / "work",
            "unit",
            tasks(1, 1, 3),
            1,
            target=target,
        )
    rows = [json.loads(s) for s in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and len({r["task"]["seed"] for r in rows}) == 1
    if target == stalled:
        assert all("lease" in r["reason"] for r in rows)


def test_disk_lock_and_stable_folds(tmp_path):
    with pytest.raises(OSError, match="low_disk"):
        disk_budget(tmp_path, 10**9)
    path = tmp_path / "lock"
    with exclusive(path):
        with pytest.raises(BlockingIOError), exclusive(path):
            pass
    with exclusive(path):
        assert path.exists()
    small = tasks(1000, 20, 98)
    assert tasks(10000, 20, 98)[: len(small)] == small
    assert [sum(t["split"] == s for t in small) for s in ("train", "val", "test")] == [
        40,
        5,
        5,
    ]
