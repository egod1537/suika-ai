from types import SimpleNamespace

import pytest

from experiment_runtime.contracts import Selection
from experiment_runtime.profiles import plan
from experiment_runtime.resource_report import metrics, resources
from experiment_runtime.studies import fingerprint
from perception.data.schemas import digest, write_json


def test_watchdog_summary_keeps_missing_values_and_distinct_memory_domains():
    result = metrics(
        [
            dict(
                at=10,
                pressure=1,
                rss_tree=101,
                max_rss=104,
                cpu_one_core=131.1,
                swap_delta=0,
            ),
            dict(
                at=15,
                pressure=2,
                rss_tree=103,
                driver_allocated_memory=92,
                cpu_one_core=41.1,
            ),
            dict(at=23, current_allocated_memory=17, driver_allocated_memory=80),
        ]
    )
    assert result["samples"] == 3 and result["max_interval_s"] == 8
    assert result["median_interval_s"] == 6.5
    assert (
        result["pressure_warning"]
        == result["pressure_normal"]
        == result["pressure_unknown"]
        == 1
    )
    assert result["swap_peak_delta"] == 0 and result["swap_max"] is None
    assert result["cpu_core_pct_median"] == pytest.approx(86.1)
    assert result["peak_rss"] == 104 and result["peak_mps_driver"] == 92
    assert result["peak_mps_tensors"] == 17
    assert result["temperature_peak"] is None and metrics([])["peak_rss"] is None
    with pytest.raises(ValueError):
        metrics([dict(at=2), dict(at=0)])
    with pytest.raises(ValueError):
        metrics([dict(swap=float("nan"))])


def test_resource_report_is_read_only_and_does_not_silently_merge_incomplete_logs(
    tmp_path,
):
    job = "j" + "a" * 16
    q = plan(
        Selection(config_id="nm-a00-smoke", idempotency_key="report"),
        "cli",
        "9" * 40,
        job,
    )
    db = SimpleNamespace(
        root=tmp_path,
        request=lambda j: q,
        job=lambda j: dict(state="blocked", reason_code="low_disk"),
        artifacts=lambda j: [],
    )
    row = resources(db, [job])[0]
    assert row["telemetry_missing"] and row["samples"] == 0
    assert row["reason"] == "low_disk" and not list(tmp_path.iterdir())
    run = tmp_path / "runs" / job
    run.mkdir(parents=True)
    (run / "resource.jsonl").write_bytes(b'{"at":1,"pressure":1}\n{"at":3')
    file = run / "result.json"
    manifest = run / "manifest.json"
    write_json(
        file, dict(job_id=job, config_id=q.config_id, commit=q.git_commit, elapsed=8.0)
    )
    write_json(manifest, dict(fingerprint=fingerprint(q)))
    artifacts = [
        dict(kind=k, hash=digest(f))
        for k, f in [("result", file), ("manifest", manifest)]
    ]
    db.artifacts = lambda j: artifacts
    db.job = lambda j: dict(state="succeeded")
    row = resources(db, [job])[0]
    assert row["elapsed_s"] == 8 and row["truncated_line"] and row["samples"] == 1
    assert row["telemetry_sha"] == digest(run / "resource.jsonl")
    with pytest.raises(ValueError, match="distinct"):
        resources(db, [job, job])
    file.write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        resources(db, [job])
    db.job = lambda j: dict(state="running")
    with pytest.raises(ValueError, match="stopped"):
        resources(db, [job])
