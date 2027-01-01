"""Offline operator command for a single explicitly approved PPO pressure recovery.

Only requeues the same request. The normal scheduler, preflight and watchdog
still own all execution. Nothing in the HTTP server calls this command.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack, closing
from pathlib import Path

from experiment_runtime.paths import BLOCK, ROOT, init, run_dir
from experiment_runtime.store import Store
from experiment_runtime.supervisor import host, preflight
from perception.data.schemas import digest, write_json
from perception.training.resource_guard import lock_available
from scripts.mac_pressure_report import report, require

SPATIAL_PIN = (
    Path(__file__).resolve().parents[1] / "configs/long_horizon/recovery_b6.json"
)
BACKUP = ("resume.json", "latest.pt", "request.json", "best.pt")
STUDY_FILES = (
    "guard_history.jsonl",
    "resource.jsonl",
    "epochs.jsonl",
    "training-cycles.jsonl",
    "checkpoint_index.json",
    "first-rollout.npz",
)


def review_spatial(db, req, folder, evidence, checkpoint):
    """An exception for one cited stop. No other campaign request is eligible."""
    pin = json.loads(SPATIAL_PIN.read_bytes())
    require(
        req.job_id == pin["job"]
        and req.config_id == pin["config"]
        and req.seed == pin["seed"]
        and req.git_commit == pin["commit"]
        and req.config_hash == pin["config_hash"]
        and checkpoint == pin["checkpoint"]
        and evidence["notice_sha256"] == pin["notice"]
        and evidence["boundary"] == pin["boundary"]
        and db.job(req.job_id)["progress"]["done"] == pin["collected_decisions"]
        and all(db.job(dep)["state"] == "succeeded" for dep in req.depends_on),
        "outside the reviewed B6 incident",
    )
    cursor = db.db.execute(
        "select position from streams where job=? and kind='epoch'", (req.job_id,)
    ).fetchone()
    require(
        cursor is not None and cursor[0] == pin["journal"]["epochs.jsonl"]["end"],
        "uncommitted epoch cursor",
    )
    for name in BACKUP + STUDY_FILES:
        path = folder / name
        require(
            not path.is_symlink()
            and path.is_file()
            and path.stat().st_size < 64 * 1024**2
            and digest(path) == pin["files"][name],
            "changed B6 evidence",
        )
    for name in ("epochs.jsonl", "training-cycles.jsonl"):
        marker = pin["journal"][name]
        with (folder / name).open("rb") as stream:
            prefix = stream.read(marker["end"])
        require(
            len(prefix) == marker["end"]
            and prefix.endswith(b"\n")
            and hashlib.sha256(prefix).hexdigest() == marker["sha"],
            "changed B6 journal",
        )
    return pin


def review_training(db, job, notice, checkpoint):
    req = db.request(job)
    require(
        req.job_type == "rl_train"
        and req.config_id in ("web-ppo-mps-long", "nm-spatial-b6-long")
        and req.profile_id == "classic512"
        and req.resources.gpu_slots == 1
        and req.checkpoint_id is None
        and req.dataset_id is None,
        "only a standalone PPO training run can be approved",
    )
    evidence = report(db, job, marker=BLOCK)
    folder = run_dir(job, db.root)
    require(
        notice == evidence["notice_sha256"] == digest(folder / "guard.json")
        and checkpoint == db.job(job)["checkpoint_id"]
        and 0 < evidence["boundary"]["epoch"] < req.limits.max_steps,
        "review does not match this job and checkpoint",
    )
    if req.config_id == "nm-spatial-b6-long":
        evidence["spatial"] = review_spatial(db, req, folder, evidence, checkpoint)
    return req, evidence


def take_lock(path, *, retiring=False):
    # launchctl can return before the idle controller releases its file lock.
    # Only allow a short grace period. Never interrupt a holder.
    deadline = time.monotonic() + (3 if retiring else 0)
    while True:
        require(not path.is_symlink(), "unexpected lock path")
        lock = lock_available(path)
        if lock is not None:
            return lock
        require(time.monotonic() < deadline, "controller or learner is still running")
        time.sleep(0.1)


def requeue(job, notice, checkpoint):
    if sys.platform != "darwin":
        raise RuntimeError("Mac only")
    init()
    with ExitStack() as locks:
        for path in (
            ROOT / "controller.lock",
            BLOCK.parent / "native.lock",
            run_dir(job) / "guard.lock",
        ):
            locks.enter_context(
                take_lock(path, retiring=path == ROOT / "controller.lock")
            )
        with closing(Store(ROOT)) as db:
            archived = None
            try:
                with db.atomic():
                    req, evidence = review_training(db, job, notice, checkpoint)
                    prior = host()
                    require(prior.get("pressure") == 1, "host pressure")
                    folder = run_dir(job)
                    record = Path(
                        tempfile.mkdtemp(prefix="pressure-review-", dir=folder)
                    )
                    files = BACKUP + STUDY_FILES if "spatial" in evidence else BACKUP
                    for name in files:
                        source = folder / name
                        if (
                            "spatial" not in evidence
                            and name == "best.pt"
                            and not source.exists()
                        ):
                            continue
                        require(
                            source.is_file()
                            and not source.is_symlink()
                            and source.stat().st_size < 64 * 1024**2,
                            "unexpected checkpoint file",
                        )
                        shutil.copyfile(source, record / name)
                        require(
                            digest(record / name) == digest(source)
                            and (
                                "spatial" not in evidence
                                or digest(source) == evidence["spatial"]["files"][name]
                            ),
                            "backup verification",
                        )
                    write_json(
                        record / "review.json",
                        dict(**evidence, checkpoint=checkpoint, mode="training_only"),
                    )
                    require(
                        digest(BLOCK) == notice and not BLOCK.is_symlink(),
                        "new stop notice",
                    )
                    BLOCK.rename(record / "safety-stop.json")
                    archived = record / "safety-stop.json"
                    require(digest(archived) == notice, "changed incident")
                    reason = preflight(req, [], prior)
                    require(reason is None, reason)
                    db.audit(
                        "cli",
                        "approve_single_training",
                        job,
                        "failed",
                        "failed",
                        True,
                        notice,
                    )
                    db.transition(job, "queued", actor="cli", stage="queued")
            except BaseException:
                if archived is not None and not os.path.lexists(BLOCK):
                    # Preserve the historical notice and restore the safety latch.
                    os.link(archived, BLOCK)
                raise
    return {"job": job, "queued": True, "boundary": evidence["boundary"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job")
    p.add_argument("--approved-notice", required=True)
    p.add_argument("--checkpoint", required=True)
    args = p.parse_args()
    print(json.dumps(requeue(args.job, args.approved_notice, args.checkpoint)))


if __name__ == "__main__":
    main()
