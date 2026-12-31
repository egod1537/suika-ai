"""A pressure review authorizes one pinned training request, never another job."""

import time
from contextlib import closing

import pytest

from experiment_runtime.contracts import GIB, Selection
from experiment_runtime.paths import init, run_dir
from experiment_runtime.store import Blocked, Store
from experiment_runtime.telemetry import system
from perception.data.schemas import digest, write_json
from scripts import mac_pressure_report as report
from scripts import mac_resume_training as cli


@pytest.fixture
def review(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    root = tmp_path / "data"
    root.mkdir(mode=0o700)
    init(root)
    marker = tmp_path / "notice.json"
    pressure = dict(
        reason="warning_pressure",
        limit="warning_pressure",
        at=time.time() - 130,
        exit_code=0,
        killed=False,
        preflight=False,
    )
    write_json(marker, pressure)
    sample = dict(pressure=1, swap=100, disk=40 * GIB, ram_available=6 * GIB)
    with closing(Store(root)) as db:
        job = db.submit(
            Selection(config_id="web-ppo-mps-long", idempotency_key="training"),
            "cli",
            "1" * 40,
        )["job_id"]
        req = db.request(job)
        folder = run_dir(job, root)
        folder.mkdir()
        db.transition(job, "preflight")
        db.transition(job, "running")
        (folder / "latest.pt").write_bytes(b"checkpoint")
        write_json(folder / "guard.json", pressure)
        write_json(folder / "attempt.json", dict(number=1))
        write_json(folder / "request.json", req.model_dump())
        receipt = folder / "resume.json"
        write_json(
            receipt,
            dict(
                stage="ppo",
                request=digest(folder / "request.json"),
                data=dict(epoch=160, step=10240, sha=digest(folder / "latest.pt")),
            ),
        )
        aid = db.add_artifact(
            job, "resume", receipt.name, digest(receipt), receipt.stat().st_size
        )
        db.transition(job, "failed", "warning_pressure", checkpoint=aid)
        # Exercise the real review interval and the report's duration calculation.
        now = time.time()
        for lag in range(90, 0, -2):
            seq = db.event(None, "resource", system(sample, 100))
            db.db.execute("update events set at=? where seq=?", (now - lag, seq))
        with pytest.raises(Blocked, match="safety_review_required"):
            db.control(job, "retry", "ordinary", "cli")
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "BLOCK", marker)
    monkeypatch.setattr(cli, "init", lambda: None)
    monkeypatch.setattr(cli, "run_dir", lambda job, root=root: run_dir(job, root))
    monkeypatch.setattr(cli, "sys", type("Mac", (), {"platform": "darwin"}))
    monkeypatch.setattr(cli, "host", lambda: sample)
    monkeypatch.setattr(cli, "preflight", lambda *_: None)
    monkeypatch.setattr(report, "host", lambda: sample)
    monkeypatch.setattr(report, "revision", lambda: "1" * 40)
    monkeypatch.setattr(report, "clean", lambda: True)
    return job, digest(marker), aid


def test_one_review_one_request(review):
    job, notice, aid = review
    answer = cli.requeue(job, notice, aid)
    assert answer["boundary"] == {"epoch": 160, "step": 10240}
    assert not cli.BLOCK.exists()
    (backup,) = cli.run_dir(job).glob("pressure-review-*")
    summary = report.read(backup / "review.json")
    assert summary["normal_samples"] == 45 and summary["normal_seconds"] == 88
    assert digest(backup / "safety-stop.json") == notice
    assert digest(backup / "latest.pt") == digest(cli.run_dir(job) / "latest.pt")
    with closing(Store(cli.ROOT, readonly=True)) as db:
        assert db.ids(("queued",)) == [job] and db.job(job)["checkpoint_id"] == aid
        assert (
            db.db.execute(
                "select count(*) from audit where action='approve_single_training'"
            ).fetchone()[0]
            == 1
        )
    with pytest.raises(ValueError):
        cli.requeue(*review)


@pytest.mark.parametrize(
    "fault", ["checkpoint", "notice", "model", "host", "lease", "preflight"]
)
def test_review_fails_closed(review, monkeypatch, fault):
    job, notice, aid = review
    params = list(review)
    if fault == "checkpoint":
        params[2] = "another"
    if fault == "notice":
        params[1] = "0" * 64
    if fault == "model":
        (cli.run_dir(job) / "latest.pt").write_bytes(b"changed")
    if fault == "host":
        monkeypatch.setattr(cli, "host", lambda: dict(pressure=2))
    if fault == "lease":
        monkeypatch.setattr(
            cli, "take_lock", lambda *_, **kw: report.require(False, "lease in use")
        )
    if fault == "preflight":
        monkeypatch.setattr(cli, "preflight", lambda *_: "warning_pressure")
    with pytest.raises(ValueError):
        cli.requeue(*params)
    assert digest(cli.BLOCK) == notice
    with closing(Store(cli.ROOT, readonly=True)) as db:
        assert not db.ids(("queued",))
        assert db.job(job)["state"] == "failed" and db.job(job)["checkpoint_id"] == aid


def test_browser_evaluation_never_eligible_for_training_review(tmp_path):
    root = tmp_path / "data"
    root.mkdir(mode=0o700)
    init(root)
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="only a standalone"):
        cli.review_training(
            SimpleNamespace(
                request=lambda _: SimpleNamespace(job_type="policy_closed_loop_eval")
            ),
            "any",
            "a",
            "b",
        )
