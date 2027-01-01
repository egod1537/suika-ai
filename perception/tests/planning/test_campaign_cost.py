"""Local copies omit checkpoints. Disk charges must come from the host snapshot."""

import json
import sqlite3

import pytest

from experiment_runtime.paths import run_dir
from planning.long_horizon.campaign_cost import snapshot, summary, total

A = "j123456789abcdef0"
B = "j123456789abcdef1"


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
