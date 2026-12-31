import sqlite3

import pytest
from pydantic import ValidationError

from experiment_runtime.contracts import (
    GIB,
    Event,
    Limits,
    Metric,
    Progress,
    Selection,
    metric,
)
from experiment_runtime.paths import confined, init
from experiment_runtime.profiles import RECIPES, input_kinds, plan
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


def test_browser_jobs_run_alone_even_if_initial_memory_looks_sufficient():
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
    for learner in ("web-ppo-mps-pilot", "web-ppo-mps-long"):
        gpu = make(learner)
        for recipe in (
            "web-rgb-cpu-pilot",
            "web-capture-mixed-100",
            "web-capture-mixed-10000",
            "web-film-high",
            "web-rgb-cpu-test-1",
            "web-rgb-cpu-validation-1",
            "web-rgb-mps-pilot",
        ):
            browser = make(recipe)
            assert admission(browser, host, [gpu]) == "slots_busy"
            assert admission(gpu, host, [browser]) == "slots_busy"
            assert (
                admission(browser, host | dict(pressure=2), [gpu]) == "warning_pressure"
            )


@pytest.mark.parametrize("stage", ["smoke", "pilot", "long"])
def test_measured_ppo_reuses_cpu_schedule_with_exclusive_mps(stage):
    key = f"web-ppo-mps-noise-{stage}"
    item = RECIPES[key]
    cpu = RECIPES[f"web-ppo-cpu-noise-{stage}"]
    assert item["options"] == cpu["options"] | dict(device="mps", partner=None)
    assert item["limits"] == cpu["limits"]
    assert item["resumable"] and item["options"]["measured"]
    assert input_kinds(item) == {
        "dataset": "noise-profile",
        "checkpoint": "search-model",
    }
    form = Selection(config_id=key, idempotency_key="noise", seed=113)
    with pytest.raises(ValueError, match="dataset selection"):
        plan(form, "cli", "1" * 40, "j")
    form = form.model_copy(update={"dataset_id": "noise"})
    with pytest.raises(ValueError, match="checkpoint selection"):
        plan(form, "cli", "1" * 40, "j")
    form = form.model_copy(update={"checkpoint_id": "policy"})
    req = plan(form, "cli", "1" * 40, "j")
    assert req.job_type == "rl_train" and req.profile_id == "classic512"
    assert req.seed == 113 and req.resources.gpu_slots == 1
    with pytest.raises(ValueError, match="perturbed rollout"):
        plan(
            form.model_copy(
                update={"limits": Limits(max_wall_seconds=180, max_steps=1)}
            ),
            "cli",
            "1" * 40,
            "j",
        )
    browser = plan(
        Selection(config_id="web-camera-check", idempotency_key="browser"),
        "cli",
        "1" * 40,
        "b",
    )
    host = dict(pressure=1, disk=40 * GIB, swap=0, ram_available=6 * GIB)
    assert admission(req, host, []) is None
    assert admission(req, host, [browser]) == "slots_busy"
    assert admission(browser, host, [req]) == "slots_busy"


@pytest.mark.parametrize("variant", ["cache", "neighbors", "neighbors-noise"])
@pytest.mark.parametrize("stage", ["smoke", "pilot", "long"])
def test_spatial_ppo_recipes_have_bounded_memory_and_equal_transition_budgets(
    variant, stage
):
    profile = RECIPES[f"web-ppo-mps-{variant}-{stage}"]
    options = profile["options"]
    measured = variant.endswith("-noise")
    assert profile["profile_id"] == "classic512"
    assert profile["job_type"] == "rl_train" and profile["resumable"]
    assert profile["resources"]["gpu_slots"] == 1 and not options.get("partner")
    assert options["measured"] == measured and bool(input_kinds(profile)) == measured
    assert options["head"] == ("surface" if variant == "cache" else "neighbors")
    assert options["cache_spatial"] and options["reward_scale"] == 48.0
    assert options["horizon"] * options["envs"] <= 2048
    assert (
        options["horizon"] * options["envs"] * profile["limits"]["max_steps"]
        == {"smoke": 5120, "pilot": 100352, "long": 1001472}[stage]
    )


def test_study_reserve(db):
    from experiment_runtime.supervisor import reserve_for
    from perception.training.resource_guard import MIN_FREE

    req = plan(
        Selection(config_id="native-incremental", idempotency_key="build"),
        "cli",
        "1" * 40,
        "build",
    )
    sample = {"pressure": 1, "disk": 30 * GIB, "swap": 100}
    assert admission(req, sample) == "low_disk"
    assert reserve_for(req) + MIN_FREE >= 30 * GIB + req.resources.estimated_disk_bytes
    assert not admission(req, sample | {"disk": 31 * GIB})
    film = plan(
        Selection(
            config_id="web-film-study",
            idempotency_key="record",
            dataset_id="a",
            checkpoint_id="b",
        ),
        "cli",
        "1" * 40,
        "film",
        "0" * 64,
    )
    assert admission(film, sample) == "low_disk"
    assert not admission(film, sample | {"disk": 31 * GIB})
    assert admission(film, sample | {"disk": 40 * GIB}, [req]) == "slots_busy"
    assert (
        reserve_for(db.request(submit(db)))
        == db.request(submit(db)).resources.estimated_disk_bytes
    )


@pytest.mark.parametrize(
    "name",
    [
        "ui-production",
        "web-export",
        "web-recheck",
        "web-film-high",
        "web-rgb-cpu-smoke",
        "web-rgb-mps-test-3",
        "web-compare-promotion",
    ],
)
def test_shared_milestone_profiles_protect_disk_in_either_order(name):
    from experiment_runtime.supervisor import reserve_for
    from perception.training.resource_guard import MIN_FREE

    def task(config):
        inputs = {slot + "_id": "a" for slot in input_kinds(RECIPES[config])}
        if RECIPES[config]["options"].get("comparison"):
            inputs["depends_on"] = ["run1", "run2"]
        return plan(
            Selection(config_id=config, idempotency_key="disk", **inputs),
            "cli",
            "1" * 40,
            "dry",
            "0" * 64 if "dataset_id" in inputs else None,
        )

    req, other = task(name), task("continuity")
    sample = dict(pressure=1, disk=30 * GIB, swap=0)
    assert admission(req, sample) == "low_disk"
    headroom = max(30 * GIB, MIN_FREE)
    size = req.resources.estimated_disk_bytes
    group = size + other.resources.estimated_disk_bytes
    assert not admission(req, sample | dict(disk=headroom + size + 1))
    assert (
        reserve_for(other, [req])
        == reserve_for(req, [other])
        == group + headroom - MIN_FREE
    )
    assert (
        admission(other, sample | dict(disk=headroom + group - 1), [req]) == "low_disk"
    )


def test_study_registry_and_duplicate_run(db):
    from experiment_runtime.studies import fingerprint, matrix, resolve

    m = matrix()
    a = resolve(m, "a02", "pilot")
    assert (
        a["model"]["encoder"] == "transformer" and m["model"]["encoder"] == "existing"
    )
    assert a["experiment"]["rollouts"] == 25
    m["variants"]["typo"] = {"ppo.invalid": 1}
    with pytest.raises(ValueError):
        resolve(m, "typo", "pilot")

    def create(key):
        return db.submit(
            Selection(config_id="nm-b02", idempotency_key=key), "cli", "a" * 40
        )["job_id"]

    with db.atomic():
        j = create("a")
        assert j == create("a")
        with pytest.raises(Conflict):
            create("b")
        for stage in ("preflight", "running", "succeeded"):
            db.transition(j, stage)
        with pytest.raises(Conflict):
            create("c")
    req = db.request(j)
    assert fingerprint(req) == fingerprint(req.model_copy(update=dict(job_id="other")))
    assert fingerprint(req) != fingerprint(
        req.model_copy(update=dict(git_commit="b" * 40))
    )
    with pytest.raises(ValueError):
        plan(
            Selection(config_id="nm-b02", seed=100, idempotency_key="nok"),
            "cli",
            "a" * 40,
            "wrong",
        )


def test_transient_storage_reservation_waits_without_reducing_free_space():
    from experiment_runtime.scheduler import waiting_for_capacity
    from experiment_runtime.supervisor import reserve_for
    from perception.training.resource_guard import MIN_FREE

    def task(name, **slots):
        return plan(
            Selection(config_id=name, idempotency_key="trial", **slots),
            "cli",
            "1" * 40,
            "dry",
        )

    capture = task("nm-web-holdout")
    decision = task("nm-screen-capture", checkpoint_id="a1")
    capacity = MIN_FREE + reserve_for(decision)
    sample = dict(pressure=1, disk=capacity + 128 * 1024**2, swap=0)
    # Both reservations do not fit. The queued one will fit by itself.
    assert admission(decision, sample, [capture]) == "low_disk"
    assert waiting_for_capacity(decision, sample, [capture])
    assert not waiting_for_capacity(decision, sample, [])
    assert not admission(decision, sample)
    # Insufficient space even after release still blocks at preflight.
    low = sample | dict(disk=capacity - 1)
    assert not waiting_for_capacity(decision, low, [capture])
    assert admission(decision, low) == "low_disk"
    assert not waiting_for_capacity(decision, sample | dict(pressure=2), [capture])
