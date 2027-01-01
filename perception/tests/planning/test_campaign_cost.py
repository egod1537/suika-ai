"""Local copies omit checkpoints. Disk charges must come from the host snapshot."""

import hashlib
import json
import sqlite3

import pytest

from experiment_runtime.paths import run_dir
from planning.long_horizon import campaign_cost
from planning.long_horizon.campaign_cost import snapshot, summary, total

A = "j123456789abcdef0"
B = "j123456789abcdef1"


@pytest.mark.parametrize(
    "fault", ["ok", "lost", "job", "killed", "epoch", "attempt", "prefix", "receipt"]
)
def test_recovery_preserves_both_costs_and_one_rollout_stream(
    tmp_path, monkeypatch, fault
):
    path = tmp_path
    stop = {
        "reason": "warning_pressure",
        "elapsed": 10,
        "killed": False,
        "exit_code": 0,
    }
    finish = stop | {"reason": "completed"}
    first = (json.dumps(stop) + "\n").encode()
    card = {
        "job": A,
        "config": "nm-spatial-b6-long",
        "config_hash": "c",
        "seed": 101131,
        "git": "v",
    }
    epoch = {"epoch": 288, "decisions": 589824, "step": 18432}
    cycle = {"attempt": 2}
    prev = b"{}\n"
    marker = {"end": len(prev), "sha": hashlib.sha256(prev).hexdigest()}
    pin = {
        **card,
        "commit": "v",
        "files": {"guard_history.jsonl": hashlib.sha256(first).hexdigest()},
        "boundary": {"epoch": 287, "step": 18368},
        "committed_decisions": 587776,
        "collected_decisions": 589824,
        "journal": {"epochs.jsonl": marker, "training-cycles.jsonl": marker},
    }
    monkeypatch.setattr(campaign_cost, "FOLDER", path)
    (path / "recovery_b6.json").write_text(json.dumps(pin))
    history = [stop, finish]
    if fault == "lost":
        history = [finish]
    elif fault == "job":
        card["job"] = B
    elif fault == "killed":
        stop["killed"] = True
    elif fault == "epoch":
        epoch["epoch"] += 1
    elif fault == "attempt":
        cycle["attempt"] = 1
    elif fault == "prefix":
        prev = b"[]\n"
    elif fault == "receipt":
        first = b" " + first
    (path / "guard_history.jsonl").write_bytes(
        first + (json.dumps(finish) + "\n").encode()
    )
    for name, data in zip(pin["journal"], [epoch, cycle], strict=True):
        (path / name).write_bytes(prev + (json.dumps(data) + "\n").encode())
    if fault == "ok":
        assert campaign_cost.boundary(path, card, history) == 587776
        assert campaign_cost.boundary(path, {"job": B}, [finish]) is None
    else:
        with pytest.raises(ValueError):
            campaign_cost.boundary(path, card, history)


def jobs(root):
    db = sqlite3.connect(root / "jobs.sqlite3")
    try:
        db.execute("create table jobs (id text,state text)")
        db.execute("create table requests (id text,body text)")
        for job, cfg, state in (
            (A, "nm-lh-a-73", "succeeded"),
            (B, "nm-spatial-test", "succeeded"),
            ("other", "another", "running"),
        ):
            q = dict(
                job_id=job,
                config_id=cfg,
                resources=dict(gpu_slots=int(job == A)),
                requested_by="private",
            )
            db.execute("insert into jobs values(?,?)", (job, state))
            db.execute("insert into requests values(?,?)", (job, json.dumps(q)))
            if job in (A, B):
                d = run_dir(job, root)
                d.mkdir(exist_ok=True, parents=True)
                (d / "guard_history.jsonl").write_bytes(
                    b'{"elapsed":2.5}\n{"elapsed":1.5}\n'
                )
                (d / "sub").mkdir()
                (d / "sub" / "tiny.dat").write_bytes(b"12")
        db.commit()
    finally:
        db.close()


def test_sealed_mac_membership_and_attempts(tmp_path):
    jobs(tmp_path)
    d = snapshot(tmp_path)
    assert set(d["files_bytes"]) == {A, B}
    assert d["wall_s"] == 8 and d["gpu_slot_s"] == 4
    assert "private" not in str(d)
    assert (
        d["files_bytes"][A]
        == 2 + (run_dir(A, tmp_path) / "guard_history.jsonl").stat().st_size
    )
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as db:
        db.execute("update jobs set state='running' where id=?", (B,))
    with pytest.raises(ValueError, match="complete"):
        snapshot(tmp_path)


def test_gpu_slot_time_does_not_count_cpu_evaluation():
    base = dict(
        job=A,
        kind="rl_train",
        gpu_slots=1,
        gpu_slot_s=4,
        wall_s=4,
        disk_bytes=10,
        attempts=2,
        samples=12,
        peak_pressure=1,
        peak_swap_delta=0,
        free_disk_min_bytes=23,
        peak_rss_bytes=10,
        peak_driver_bytes=None,
    )
    other = base | dict(
        job=B, kind="rl_eval", gpu_slots=0, gpu_slot_s=0, wall_s=6, peak_pressure=2
    )
    rows = [base, other]
    host = dict(wall_s=10, gpu_slot_s=4, files_bytes={A: 10, B: 10})
    result = summary(rows, host)
    assert (
        result["charged"]["gpu_slot_s"] == 4 and result["charged"]["peak_pressure"] == 2
    )
    assert (
        result["charged"]["attempts"] == 4
        and result["charged"]["peak_driver_bytes"] is None
    )
    assert result["remaining"]["wall_s"] == result["limits"]["wall_s"] - 10
    for bad in (dict(wall_s=9), dict(gpu_slot_s=10), dict(files_bytes={A: 10})):
        with pytest.raises(ValueError, match="membership"):
            summary(rows, host | bad)
    for invalid in ([other, other], [base | dict(gpu_slot_s=1)], []):
        with pytest.raises(ValueError):
            total(invalid)
