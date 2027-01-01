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
def review(tmp_path, monkeypatch, request):
    pytest.importorskip("fcntl")
    root = tmp_path / "data"
    root.mkdir(mode=0o700)
    init(root)
    marker = tmp_path / "notice.json"
    pressure = {
        "reason": "warning_pressure",
        "limit": "warning_pressure",
        "at": time.time() - 130,
        "exit_code": 0,
        "killed": False,
        "preflight": False,
    }
    write_json(marker, pressure)
    sample = {"pressure": 1, "swap": 100, "disk": 40 * GIB, "ram_available": 6 * GIB}
    with closing(Store(root)) as db:
        config = getattr(request, "param", "web-ppo-mps-long")
        params = {"seed": 101131} if config == "nm-spatial-b6-long" else {}
        job = db.submit(
            Selection(config_id=config, idempotency_key="training", **params),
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
        write_json(folder / "attempt.json", {"number": 1})
        write_json(folder / "request.json", req.model_dump())
        receipt = folder / "resume.json"
        write_json(
            receipt,
            {
                "stage": "ppo",
                "request": digest(folder / "request.json"),
                "data": {
                    "epoch": 160,
                    "step": 10240,
                    "sha": digest(folder / "latest.pt"),
                },
            },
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


@pytest.mark.parametrize("review", ["nm-spatial-b6-long"], indirect=True)
@pytest.mark.parametrize(
    "fault", ["none", "job", "seed", "notice", "cursor", "tail", "hash"]
)
def test_one_spatial_receipt(review, tmp_path, monkeypatch, fault):
    job, notice, aid = review
    folder = cli.run_dir(job)
    with closing(Store(cli.ROOT)) as db:
        req = db.request(job)
        with pytest.raises(ValueError, match="outside the reviewed B6"):
            cli.review_training(db, *review)
        (folder / "best.pt").write_bytes(b"best")
        for name in cli.STUDY_FILES:
            (folder / name).write_bytes(b"{}\n")
        db.db.execute(
            "insert into streams values(?,?,?)",
            (job, "epoch", 2 if fault == "cursor" else 3),
        )
        pin = {
            "job": job,
            "config": req.config_id,
            "seed": req.seed,
            "commit": req.git_commit,
            "config_hash": req.config_hash,
            "checkpoint": aid,
            "notice": notice,
            "boundary": {"epoch": 160, "step": 10240},
            "collected_decisions": db.job(job)["progress"]["done"],
            "files": {k: digest(folder / k) for k in cli.BACKUP + cli.STUDY_FILES},
            "journal": {
                k: {"end": 3, "sha": digest(folder / k)}
                for k in ("epochs.jsonl", "training-cycles.jsonl")
            },
        }
    if fault in ("job", "seed", "notice"):
        pin[fault] = "different"
    if fault == "tail":
        (folder / "training-cycles.jsonl").write_bytes(b"{}\n{}\n")
    if fault == "hash":
        pin["journal"]["training-cycles.jsonl"]["sha"] = "f" * 64
    monkeypatch.setattr(cli, "SPATIAL_PIN", tmp_path / "case.json")
    write_json(cli.SPATIAL_PIN, pin)
    if fault == "none":
        assert cli.requeue(*review)["queued"]
        (backup,) = folder.glob("pressure-review-*")
        assert report.read(backup / "review.json")["spatial"] == pin
        assert all(digest(backup / k) == v for k, v in pin["files"].items())
        with closing(Store(cli.ROOT, readonly=True)) as db:
            assert db.ids(("queued",)) == [job]
    else:
        with pytest.raises(ValueError):
            cli.requeue(*review)
        assert digest(cli.BLOCK) == notice
        with closing(Store(cli.ROOT, readonly=True)) as db:
            assert not db.ids(("queued",)) and db.job(job)["state"] == "failed"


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
        monkeypatch.setattr(cli, "host", lambda: {"pressure": 2})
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
