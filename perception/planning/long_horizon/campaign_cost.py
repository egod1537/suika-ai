"""Reconcile an idle Mac campaign with exported receipts. No controller changes."""

import argparse
import json
import math
import os
import sqlite3
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import ROOT, run_dir
from perception.data.schemas import digest

from .curves import read, read_lines
from .evidence import ALLOWED, JOB
from .freeze import PROTOCOL
from .public_records import check_ids, export, job_card, table


def snapshot(root):
    """Read job membership, aggregate resource counters and file sizes on the host."""
    sql = """select r.id,j.state,r.body from requests r join jobs j using(id)
       where json_extract(r.body,'$.config_id') like 'nm-spatial-%'
          or json_extract(r.body,'$.config_id') like 'nm-lh-%' order by r.id"""
    db = sqlite3.connect(
        (root / "jobs.sqlite3").as_uri() + "?mode=ro", uri=True, timeout=3
    )
    try:
        jobs = db.execute(sql).fetchall()
        sizes = {}
        wall = gpu = 0.0
        for job, state, raw in jobs:
            if not JOB.fullmatch(job) or state != "succeeded":
                raise ValueError("snapshot requires a complete set of sealed jobs")
            req = json.loads(raw)
            if req["job_id"] != job or not req["config_id"].startswith(ALLOWED):
                raise ValueError("inconsistent strategy request")
            path = run_dir(job, root)
            elapsed = sum(
                float(r["elapsed"]) for r in read_lines(path / "guard_history.jsonl")
            )
            wall += elapsed
            gpu += elapsed * req["resources"]["gpu_slots"]
            sizes[job] = sum(
                os.stat(Path(directory) / name, follow_symlinks=False).st_size
                for directory, _, names in os.walk(path, followlinks=False)
                for name in names
            )
        if not jobs or jobs != db.execute(sql).fetchall():
            raise ValueError("job list changed")
    finally:
        db.close()
    return dict(files_bytes=sizes, wall_s=wall, gpu_slot_s=gpu)


def record(folder, job, size):
    path = folder / job
    card = job_card(path)
    c = card["cost"]
    cfg = card["config"]
    rq = read(path / "manifest.json")["request"]
    history = read_lines(path / "guard_history.jsonl")
    if (
        any(
            q["reason"] != "completed" or q["killed"] or q["exit_code"] != 0
            for q in history
        )
        or rq["job_id"] != job
        or rq["config_hash"] != card["config_hash"]
        or type(size) != int
        or size <= 0
        or not cfg.startswith(ALLOWED)
    ):
        raise ValueError("review failed or incomplete attempts separately")
    slots = card["resources"]["gpu_slots"]
    result = dict(
        job=job,
        config=cfg,
        kind=rq["job_type"],
        seed=card["seed"],
        commit=card["git"],
        config_sha256=card["config_hash"],
        guard_sha256=digest(path / "guard_history.jsonl"),
        manifest_sha256=digest(path / "manifest.json"),
        resources_sha256=digest(path / "resource.jsonl")
        if (path / "resource.jsonl").is_file()
        else None,
        attempts=len(history),
        samples=c["samples"],
        wall_s=c["wall_s"],
        gpu_slots=slots,
        gpu_slot_s=c["wall_s"] * slots,
        wall_limit_s=card["limits"]["max_wall_seconds"],
        workers=card["resources"]["cpu_workers"],
        disk_bytes=size,
        peak_rss_bytes=c["peak_rss_bytes"],
        peak_pressure=c["peak_pressure"],
        peak_swap_delta=c["peak_swap_delta"],
        free_disk_min_bytes=c["free_disk_min_bytes"],
        peak_driver_bytes=c["peak_driver_bytes"],
        final_reason=history[-1]["reason"],
    )
    return result


def total(rows):
    if not rows or len(rows) != len({q["job"] for q in rows}):
        raise ValueError("duplicate or missing jobs")
    for r in rows:
        if (
            r["wall_s"] <= 0
            or not math.isfinite(r["wall_s"])
            or r["gpu_slots"] not in (0, 1)
            or r["gpu_slot_s"] != r["wall_s"] * r["gpu_slots"]
            or r["attempts"] < 1
            or r["disk_bytes"] <= 0
        ):
            raise ValueError("unaccounted resources")

    def observed(name, op):
        return op((r[name] for r in rows if r[name] is not None), default=None)

    return dict(
        jobs=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("attempts", "samples", "wall_s", "gpu_slot_s", "disk_bytes")
        },
        **{
            k: observed(k, max)
            for k in (
                "peak_rss_bytes",
                "peak_pressure",
                "peak_swap_delta",
                "peak_driver_bytes",
            )
        },
        free_disk_min_bytes=observed("free_disk_min_bytes", min),
    )


def summary(rows, host):
    check_ids([r["job"] for r in rows])
    info = total(rows)
    if {r["job"]: r["disk_bytes"] for r in rows} != host["files_bytes"] or any(
        not math.isclose(info[k], host[k], abs_tol=1e-6, rel_tol=0)
        for k in ("wall_s", "gpu_slot_s")
    ):
        raise ValueError("different job membership or recorded cost")
    limits = dict(
        wall_s=PROTOCOL["max_total_wall_hours"] * 3600,
        gpu_slot_s=PROTOCOL["max_total_gpu_hours"] * 3600,
        disk_bytes=PROTOCOL["max_disk_gb"] * 10**9,
    )
    return dict(
        protocol=digest_obj(PROTOCOL),
        charged=info,
        limits=limits,
        remaining={k: v - info[k] for k, v in limits.items()},
        by_kind={
            key: total([q for q in rows if q["kind"] == key])
            for key in sorted({r["kind"] for r in rows})
        },
        scope="Complete Mac nm-lh and nm-spatial job directories at an idle boundary. GPU slot seconds include evaluation inside training. Wall time sums guarded task durations. Disk includes job files only. External CPU studies, pretraining and analysis machines are separate. Temperature unavailable.",
    )


def publish(host, folder, out):
    check_ids(list(host["files_bytes"]))
    rows = [record(folder, j, n) for j, n in sorted(host["files_bytes"].items())]
    result = summary(rows, host)
    path = out / "campaign-cost.csv"
    export(path, table(tuple(rows[0]), rows))
    export(path.with_suffix(".json"), dict(**result, rows_sha256=digest(path)))
    print(result["charged"], result["remaining"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", action="store_true")
    mode.add_argument("--host", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    ap.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    if args.snapshot:
        print(json.dumps(snapshot(ROOT), sort_keys=True, allow_nan=False))
    else:
        publish(read(args.host), args.folder, args.out)
