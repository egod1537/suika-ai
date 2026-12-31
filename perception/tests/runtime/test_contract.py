import sqlite3

import pytest
from pydantic import ValidationError

from experiment_runtime.contracts import (
    GIB,
    Event,
    Metric,
    Progress,
    Selection,
    metric,
)
from experiment_runtime.paths import confined, init
from experiment_runtime.profiles import plan
from experiment_runtime.scheduler import Scheduler
from experiment_runtime.store import Blocked, Conflict, Store
from experiment_runtime.supervisor import admission
from experiment_runtime.telemetry import redact, system


@pytest.fixture
def db(tmp_path):
    tmp_path.chmod(0o700)
    init(tmp_path)
    db = Store(tmp_path)
    yield db
    db.close()


def submit(db, key="k", **kw):
    with db.atomic():
        return db.submit(
            Selection(config_id="continuity", idempotency_key=key, **kw),
            "cli",
            "1" * 40,
        )["job_id"]


def test_ledger(db):
    j = submit(db)
    assert j == submit(db)
    with pytest.raises(Conflict):
        submit(db, seed=250)
    with pytest.raises(KeyError):
        submit(db, "missing", depends_on=["unknown"])
    k = submit(db, "second", depends_on=[j])
    assert Scheduler(db).check_dependencies(db.request(k)) == "waiting"
    with pytest.raises(sqlite3.IntegrityError):
        db.db.execute("update requests set body='{}'")
    with db.atomic():
        db.control(j, "stop", "s", "cli")
    assert Scheduler(db).check_dependencies(db.request(k)) == "dependency_failed"
    assert [e["event_id"] for e in db.events(after=1)] == [2, 3]
    for e in db.events():
        Event.model_validate(e)
    assert db.job(j)["state"] == "stopped"
    db.backup()
    assert list((db.root / "backups").iterdir())
    reader = Store(db.root, readonly=True)
    assert reader.request(j) == db.request(j)
    with pytest.raises(sqlite3.OperationalError):
        reader.db.execute("delete from jobs")
    reader.close()


def test_queue(db):
    for i in range(32):
        submit(db, "k" + str(i))
    with pytest.raises(Blocked):
        submit(db, "more")
    assert submit(db, "k0")


def test_transition_and_rollback(db):
    j = submit(db)
    with pytest.raises(Conflict):
        with db.atomic():
            db.transition(j, "preflight")
            db.transition(j, "succeeded")
    assert db.job(j)["state"] == "queued"
    db.transition(j, "preflight")
    db.transition(j, "running")
    db.control(j, "pause", "abc", "cli")
    assert db.control(j, "pause", "abc", "cli")["state"] == "pausing"
    with pytest.raises(Conflict):
        db.control(j, "stop", "abc", "cli")
    db.transition(j, "paused")
    with pytest.raises(Conflict):
        db.control(j, "resume", "xyz", "cli")


def test_fake_health(db):
    req = db.request(submit(db))
    s = {"pressure": 1, "swap": 100, "disk": 40 * GIB}
    assert not admission(req, s)
    assert admission(req, s | {"pressure": 2}) == "warning_pressure"
    assert admission(req, s | {"pressure": 4}) == "critical_pressure"
    assert admission(req, {}) == "telemetry_failure"
    assert admission(req, s | {"disk": 20 * GIB}) == "low_disk"
    assert admission(req, s | {"swap": 2 * GIB}, previous=s) == "swap_growth"
    assert admission(req, s, [req]) == "slots_busy"
    assert system(s, 100)["gpu_load"]["available"] is False


def test_paths_and_redaction(tmp_path):
    (tmp_path / "fake").symlink_to(tmp_path)
    for part in (
        "fake/target",
        "/etc/private",
        "../../run",
        "dir/../stuff",
        "..\\target",
    ):
        with pytest.raises(ValueError):
            confined(tmp_path, part)
    assert redact("Authorization: private") == "[redacted]"
    assert "username" not in redact("/Users/username/local")
    assert len(redact("x" * 10000)) == 1500


def test_limits_and_metrics():
    with pytest.raises(ValidationError):
        Selection(config_id="continuity", idempotency_key="x", shell="test")
    with pytest.raises(ValidationError):
        Progress(done=2, total=1, unit="steps")
    with pytest.raises(ValidationError):
        Metric(value=None, available=False, unit="ms")
    with pytest.raises(ValueError):
        metric(float("nan"))
    with pytest.raises(ValueError):
        plan(
            Selection(
                config_id="continuity",
                idempotency_key="key",
                limits={"max_wall_seconds": 125},
            ),
            "cli",
            "0" * 40,
            "j",
        )
    with pytest.raises(ValidationError):
        Event(
            event_id=1,
            timestamp_utc="missing",
            monotonic_ns=1,
            source="a",
            stage="a",
            kind="resource",
            metrics={},
        )


def test_overlap_is_restricted_to_the_fixed_work_pair():
    def make(recipe, data=False):
        return plan(
            Selection(
                config_id=recipe, idempotency_key="k", dataset_id="a1" if data else None
            ),
            "cli",
            "3" * 40,
            "j",
        )

    host = {"pressure": 1, "disk": 40 * GIB, "swap": 200, "ram_available": 4 * GIB}
    gpu = make("overlap-learner", True)
    cpu = make("overlap-producer")
    assert admission(cpu, host, [gpu]) is None
    assert admission(gpu, host, [cpu]) is None
    assert admission(gpu, host, [make("serial-producer")]) == "slots_busy"
    assert admission(cpu, host, [cpu]) == "slots_busy"
    assert admission(gpu, host, [gpu]) == "slots_busy"
    assert admission(gpu, host, [cpu, cpu]) == "slots_busy"
    assert (
        admission(cpu, host | dict(ram_available=GIB), [gpu]) == "insufficient_headroom"
    )
    assert admission(cpu, host | dict(pressure=2), [gpu]) == "warning_pressure"
    assert admission(cpu, host | dict(disk=20 * GIB), [gpu]) == "low_disk"
    assert admission(cpu, host, [make("cnn-tune-b4-w2", True)]) == "slots_busy"
    vector = make("ppo-mps-vector-pilot")
    large = make("teacher-paired-4")
    for teacher in (make("teacher-paired-2"), large):
        assert admission(vector, host, [teacher]) is None
        assert admission(teacher, host, [vector]) is None
        assert admission(teacher, host, [gpu]) == "slots_busy"
        assert admission(vector, host, [teacher, cpu]) == "slots_busy"
        assert (
            admission(vector, host | {"pressure": 2}, [teacher]) == "warning_pressure"
        )
    assert admission(vector, host, [make("teacher-scale")]) == "slots_busy"
    assert admission(vector, host, [cpu]) == "slots_busy"
    assert admission(large, host, [make("ppo-mps-query")]) == "slots_busy"
    assert admission(large, host, [vector], host | {"swap": -2 * GIB}) == "swap_growth"
    # A queued exclusive build should remain queued while a browser owns RAM.
    assert (
        admission(make("native-check"), host, [make("web-camera-check")])
        == "slots_busy"
    )
    cnn = make("web-cnn-train", True)
    policy = make("web-ppo-cpu-pilot")
    assert admission(cnn, host, [policy]) is None
    assert admission(policy, host, [cnn]) is None
    assert admission(cnn, host, [make("web-ppo-mps-pilot")]) == "slots_busy"
    assert admission(cnn, host, [large]) == "slots_busy"
    assert admission(policy, host, [vector]) == "slots_busy"


def test_web_pilot_has_room_for_one_learner_but_final_tests_are_exclusive():
    def make(name):
        return plan(
            Selection(
                config_id=name,
                idempotency_key="key",
                checkpoint_id="a" if "ppo" not in name else None,
            ),
            "cli",
            "1" * 40,
            "j",
        )

    host = dict(pressure=1, disk=40 * GIB, swap=0, ram_available=6 * GIB)
    gpu = make("web-ppo-mps-pilot")
    play = make("web-rgb-cpu-pilot")
    assert admission(play, host, [gpu]) is None
    assert (
        admission(play, host | dict(ram_available=4 * GIB), [gpu])
        == "insufficient_headroom"
    )
    assert admission(play, host | dict(pressure=2), [gpu]) == "warning_pressure"
    assert admission(gpu, host, [make("web-film-high")]) is None
    for name in ("web-capture-mixed-100", "web-capture-mixed-10000"):
        mixed = make(name)
        assert admission(mixed, host, [gpu]) is None
        assert admission(gpu, host, [mixed]) is None
        assert (
            admission(gpu, host | {"ram_available": 4 * GIB}, [mixed])
            == "insufficient_headroom"
        )
        assert admission(mixed, host, [play]) == "slots_busy"
    assert admission(gpu, host, [make("web-rgb-cpu-test-1")]) == "slots_busy"
    assert admission(gpu, host, [make("web-rgb-cpu-validation-1")]) == "slots_busy"
    assert admission(gpu, host, [make("web-rgb-mps-pilot")]) == "slots_busy"
