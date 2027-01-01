"""Additional accounting under the existing watchdog, across single-job process boundaries."""

import json
import os
import sqlite3

from .paths import ROOT, run_dir


def budget(p, request, *, gpu_s, wall_s, disk_bytes):
    remaining = dict(
        gpu_seconds=p["max_total_gpu_hours"] * 3600 - gpu_s,
        wall_seconds=p["max_total_wall_hours"] * 3600 - wall_s,
        disk_bytes=p["max_disk_gb"] * 10**9 - disk_bytes,
    )
    wall = request.limits.max_wall_seconds
    if (
        remaining["wall_seconds"] < wall
        or request.resources.gpu_slots
        and remaining["gpu_seconds"] < wall
        or remaining["disk_bytes"] < request.resources.estimated_disk_bytes
    ):
        raise InterruptedError("campaign resource_blocked")
    return remaining


def reserve(c):
    from planning.long_horizon.protocol import read_protocol

    protocol = read_protocol()
    gpu_s = wall_s = disk = 0
    db = sqlite3.connect(
        (ROOT / "jobs.sqlite3").as_uri() + "?mode=ro", uri=True, timeout=3
    )
    try:
        for job, body in db.execute("""select id,body from requests where
                json_extract(body,'$.config_id') like 'nm-spatial-%' or
                json_extract(body,'$.config_id') like 'nm-lh-%'"""):
            path = run_dir(job)
            req = json.loads(body)
            if not path.is_dir():
                continue
            # A resumed job's finished attempts still consume the budget.
            history = path / "guard_history.jsonl"
            if history.is_file():
                spent = sum(
                    float(json.loads(line)["elapsed"])
                    for line in history.read_bytes().splitlines()
                    if line
                )
                gpu_s += spent * req["resources"]["gpu_slots"]
                wall_s += spent
            for directory, _, files in os.walk(path, followlinks=False):
                for name in files:
                    try:
                        disk += os.stat(
                            os.path.join(directory, name), follow_symlinks=False
                        ).st_size
                    except FileNotFoundError:
                        continue
    finally:
        db.close()
    return budget(protocol, c.req, gpu_s=gpu_s, wall_s=wall_s, disk_bytes=disk)
