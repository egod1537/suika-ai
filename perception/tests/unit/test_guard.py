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
        == "warning_pressure"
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


def test_tree_driver_swapout_and_missing_telemetry():
    from perception.training.resource_guard import preflight_reason

    assert preflight_reason({"pressure": 1}) == "telemetry_failure"
    assert preflight_reason(sample() | {"disk": 20 * GIB}, GIB) == "low_disk"
    for fields, reason in [
        ({"rss_tree": 8 * GIB}, "tree_rss"),
        (
            {"driver_allocated_memory": 4 * GIB, "recommended_max_memory": 9 * GIB},
            "driver",
        ),
        (
            {"driver_allocated_memory": 6 * GIB, "recommended_max_memory": 20 * GIB},
            "driver",
        ),
    ]:
        b = Budget(0)
        assert [b.reason(sample() | fields) for _ in range(3)] == [None, None, reason]
    b = Budget(5 * GIB)
    assert b.reason(sample() | dict(swap=5 * GIB, paged_bytes=10, at=1)) is None
    assert (
        b.reason(sample() | dict(swap=5 * GIB, paged_bytes=GIB, at=8)) == "swap_growth"
    )


def test_stale_pid_missing_heartbeat_and_telemetry(tmp_path):
    import psutil

    from perception.training.resource_guard import alive, read_heartbeat

    state = {"pid": os.getpid(), "created": psutil.Process().create_time()}
    assert alive(state) and not alive(state | {"created": 1})
    with pytest.raises(TimeoutError):
        read_heartbeat(tmp_path, 12, 1, 70)
    file = tmp_path / "trainer.json"
    file.write_text(json.dumps({"pid": 12, "at": 1}))
    with pytest.raises(TimeoutError):
        read_heartbeat(tmp_path, 12, 1, 80)
    with pytest.raises(ValueError):
        read_heartbeat(tmp_path, 12, 1, 10)

    def broken(_):
        raise OSError("synthetic")

    with pytest.raises(RuntimeError):
        supervise(["never-started"], tmp_path, 1, broken)
    assert (
        json.loads((tmp_path / "guard.json").read_bytes())["reason"]
        == "telemetry_failure"
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX supervisor")
@pytest.mark.parametrize(
    "field,reason",
    [
        ("rss_tree", "memory_budget"),
        ("pressure", "warning_pressure"),
        ("swap", "swap_growth"),
        ("telemetry", "telemetry_failure"),
    ],
)
def test_child_low_synthetic_budgets(tmp_path, field, reason):
    worker = tmp_path / "child.py"
    worker.write_text(
        "import sys, time, signal\nfrom pathlib import Path\n"
        "def stop(*_):\n Path('"
        + tmp_path.as_posix()
        + "/saved').touch()\n raise SystemExit\n"
        "signal.signal(signal.SIGTERM,stop)\nPath('"
        + tmp_path.as_posix()
        + "/ready').touch()\ntime.sleep(10)\n"
    )

    def measure(path):
        if (path / "ready").exists():
            if field == "telemetry":
                raise OSError()
            if field == "rss_tree":
                return sample() | dict(
                    driver_allocated_memory=7 * GIB, recommended_max_memory=15 * GIB
                )
            return sample() | {field: 2 if field == "pressure" else 2 * GIB}
        return sample()

    supervise([sys.executable, str(worker)], tmp_path, 4, measure, 0.03, 1)
    assert (tmp_path / "saved").exists()
    assert json.loads((tmp_path / "guard.json").read_bytes())["reason"] == reason
