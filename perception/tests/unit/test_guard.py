import json
import os
import sys

import pytest

from perception.training.resource_guard import GIB, Budget, supervise


def sample():
    return dict(swap=0, disk=30 * GIB, max_rss=0, pressure=1)


def test_sustained_limits_and_reset():
    for key, value, reason in [
        ("disk", 1, "low_disk"),
        ("max_rss", 6 * GIB, "process_rss"),
        ("pressure", 2, "warning_pressure"),
        ("swap", 2 * GIB, "swap_growth"),
    ]:
        budget = Budget(0)
        bad = sample() | {key: value}
        assert budget.reason(bad) is None
        assert budget.reason(sample()) is None
        assert [budget.reason(bad) for _ in range(3)] == [None, None, reason]
    assert Budget(0).reason(sample() | {"pressure": 4}) == "critical_pressure"


def test_preflight_refuses_without_starting(tmp_path):
    with pytest.raises(RuntimeError, match="budget"):
        supervise(
            ["invalid-executable"], tmp_path, 2, lambda p: sample() | {"pressure": 2}
        )
    assert (
        json.loads((tmp_path / "guard.json").read_text())["reason"]
        == "preflight_pressure_or_disk"
    )


@pytest.mark.skipif(os.name != "posix", reason="native watchdog uses POSIX signals")
def test_child_receives_checkpoint_request(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(
        "import signal,time,sys\nfrom pathlib import Path\n"
        "def stop(*_):\n Path(sys.argv[1],'saved').touch()\n raise SystemExit\n"
        "signal.signal(signal.SIGTERM,stop)\nPath(sys.argv[1],'ready').touch()\ntime.sleep(5)"
    )

    def measure(path):
        return sample() | {"pressure": 4 if (tmp_path / "ready").exists() else 1}

    assert (
        supervise(
            [sys.executable, str(script), str(tmp_path)], tmp_path, 3, measure, 0.02, 1
        )
        == 0
    )
    assert (tmp_path / "saved").exists()
    assert (
        json.loads((tmp_path / "guard.json").read_text())["reason"]
        == "critical_pressure"
    )
