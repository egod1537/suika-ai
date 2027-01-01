"""Read-only evidence for an operator reviewing a pressure stop.

This command never restarts a process, writes the ledger or removes a stop.
Run with the same PYTHONPATH, interpreter and runtime as mac_runtime.sh.
"""

import argparse
import json
import math
import time
from contextlib import closing

from experiment_runtime.contracts import ACTIVE
from experiment_runtime.paths import BLOCK, ROOT, clean, revision, run_dir
from experiment_runtime.profiles import RECIPES, recipe_digest
from experiment_runtime.store import Store
from experiment_runtime.supervisor import admission, host
from experiment_runtime.worker import read
from perception.data.schemas import digest
from perception.training.resource_guard import alive


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_stop(item):
    require(
        item.get("reason") == item.get("limit") == "warning_pressure"
        and item.get("exit_code") == 0
        and item.get("killed") is False
        and item.get("preflight") is False
        and math.isfinite(item.get("at", -math.inf)),
        "expected a graceful sustained-pressure stop",
    )


def check_samples(samples, now):
    # Require a continuous normal interval, not a single reading after a spike.
    require(
        len(samples) >= 30
        and 0 <= now - samples[-1][0] <= 12
        and samples[-1][0] - samples[0][0] >= 60
        and all(0 < b[0] - a[0] <= 10 for a, b in zip(samples, samples[1:])),
        "no recent continuous telemetry",
    )
    require(
        all(m.get("pressure", {}).get("value") == "normal" for _, m in samples),
        "pressure still high or unknown",
    )
    swap = [m.get("swap", {}).get("value") for _, m in samples]
    require(
        all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in swap)
        and max(swap) <= swap[0],
        "swap not stable",
    )
    return swap[-1]


def check_checkpoint(db, request):
    job = request.job_id
    p = run_dir(job, db.root)
    job_state = db.job(job)
    require(
        job_state["state"] == "failed"
        and job_state["reason_code"] == "warning_pressure"
        and job_state["checkpoint_id"]
        and read(p / "attempt.json").get("number") == 1
        and RECIPES[request.config_id]["resumable"],
        "only a first graceful warning with a checkpoint can be reviewed",
    )
    stopped = read(p / "guard.json")
    check_stop(stopped)
    require(
        not any(alive(read(p / name)) for name in ("owned.json", "child.json")),
        "live lease",
    )
    require(
        request.git_commit == revision()
        and recipe_digest(RECIPES[request.config_id]) == request.config_hash
        and request.model_dump() == read(p / "request.json"),
        "pinned code and recipe required",
    )
    artifact = db.artifact(job_state["checkpoint_id"])
    path = p / "resume.json"
    require(
        not path.is_symlink()
        and artifact["kind"] == "resume"
        and artifact["job"] == job
        and path.stat().st_size == artifact["bytes"]
        and digest(path) == artifact["hash"],
        "invalid checkpoint receipt",
    )
    data = read(path)
    require(data["request"] == digest(p / "request.json"), "changed request")
    progress = data["data"]
    if data["stage"] == "ppo" and request.job_type == "rl_train":
        require(
            not (p / "latest.pt").is_symlink()
            and digest(p / "latest.pt") == progress["sha"],
            "model identity",
        )
        boundary = dict(epoch=progress["epoch"], step=progress["step"])
    elif data["stage"] == "web_rgb" and request.job_type == "policy_closed_loop_eval":
        n = progress["next"]
        require(
            type(n) is int and 0 < n <= request.limits.max_episodes, "no completed game"
        )
        hashes = progress.get("episodes")
        if "reference" in progress or hashes is not None:
            require(
                isinstance(hashes, list)
                and len(hashes) == n
                and digest(p / "gt.json") == progress.get("reference"),
                "changed reference",
            )
        for i in range(n):
            f = p / f"rgb-{i:04d}.json"
            if hashes is not None:
                require(
                    not f.is_symlink() and digest(f) == hashes[i], "changed episode"
                )
            require(f.is_file() and not f.is_symlink(), "missing game record")
            row = read(f)
            require(
                row["episode"] == i
                and len(row["commands"]) == row["length"]
                and row["commands"][0]["tick"] == 0
                and row["terminal"]
                and not row["error"]
                and not row["illegal"],
                "incomplete game record",
            )
        boundary = dict(episodes=n, episode_hashes=hashes is not None)
    else:
        raise ValueError("no checkpoint reader for this workload")
    return stopped, boundary


def report(db, job, marker=BLOCK):
    req = db.request(job)
    require(
        clean() and not db.ids((*ACTIVE, "queued")),
        "expected idle controller and clean repository",
    )
    stopped, boundary = check_checkpoint(db, req)
    require(marker.is_file() and not marker.is_symlink(), "missing pressure notice")
    incident = read(marker)
    check_stop(incident)
    require(abs(stopped["at"] - incident["at"]) <= 15, "unrelated safety notice")
    now = time.time()
    samples = [
        (at, json.loads(body)["metrics"])
        for at, body in db.db.execute(
            "SELECT at,body FROM events WHERE kind='resource' AND at>? ORDER BY at",
            (max(incident["at"], now - 100),),
        )
    ]
    swap = check_samples(samples, now)
    status = host()
    require(
        status.get("swap", math.inf) <= swap and admission(req, status) is None,
        "current host preflight",
    )
    return dict(
        job_id=job,
        reason=incident["reason"],
        boundary=boundary,
        normal_samples=len(samples),
        normal_seconds=round(samples[-1][0] - samples[0][0], 1),
        swap_bytes=swap,
        free_ram_bytes=status["ram_available"],
        free_disk_bytes=status["disk"],
        commit=req.git_commit,
        notice_sha256=digest(marker),
        idle=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", nargs="+")
    args = p.parse_args()
    with closing(Store(ROOT, readonly=True)) as db:
        for job in args.job:
            print(json.dumps(report(db, job), sort_keys=True))


if __name__ == "__main__":
    main()
