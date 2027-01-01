"""Create or verify a private, portable read-only copy of sealed research data.

This module never imports a policy, loads pickle data, or updates a scheduler row.
Weight, log and replay files stay outside version control.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiment_runtime.paths import ROOT, confined, run_dir
from perception.data.schemas import digest, write_json

MAX_BYTES = 768 * 1024**2
JOB = re.compile(r"j[0-9a-f]{16}")
NAME = re.compile(r"[a-z0-9][-a-z0-9]{0,55}")
ITEM = re.compile(
    r"(?:[a-z0-9_-]+[.](?:jsonl?|parquet|md|npz)|actor[.]weights[.]pt|replays/[a-z0-9_]+/[0-9]{3}[.]json[.]gz)"
)
ALLOWED = ("nm-lh-", "nm-spatial-")
RETAIN_REMOTE = {"latest", "best", "resume", "search-model"}


def read(path):
    return json.loads(path.read_bytes())


def evidence_files(db, root, job, *, all_games):
    req = db.execute(
        "select r.body,j.state from requests r join jobs j using(id) where r.id=?",
        (job,),
    ).fetchone()
    if not req or req[1] != "succeeded":
        raise ValueError("only successful sealed jobs")
    request = json.loads(req[0])
    if request["job_id"] != job or not request["config_id"].startswith(ALLOWED):
        raise ValueError("outside strategy campaign")
    base = run_dir(job, root)
    records = db.execute(
        "select id,kind,path,hash,bytes from artifacts where job=? order by rowid",
        (job,),
    ).fetchall()
    catalog = {}
    names = {}

    def add(name, sha=None):
        if not ITEM.fullmatch(name):
            raise ValueError("unexpected report file")
        target = confined(base, name)
        if (
            not target.is_file()
            or target.stat().st_nlink != 1
            or target.stat().st_size > MAX_BYTES
        ):
            raise ValueError("invalid report")
        actual = digest(target)
        if sha and actual != sha or name in names and names[name] != actual:
            raise ValueError("changed evidence")
        names[name] = actual

    for aid, kind, name, sha, size in records:
        catalog[kind] = dict(id=aid, sha256=sha, bytes=size, path=name)
        if kind not in RETAIN_REMOTE:
            add(name, sha)
    if not {"manifest", "result"} <= catalog.keys():
        raise ValueError("missing manifests")
    for name in ("resource.jsonl", "guard_history.jsonl", "guard.json"):
        if (base / name).is_file():
            add(name)
    if "checkpoint-index" in catalog:
        index = read(base / catalog["checkpoint-index"]["path"])
        meta = read(base / catalog["run-manifest"]["path"])
        if (
            meta["checkpoint_index_hash"] != catalog["checkpoint-index"]["sha256"]
            or meta["stop_reason"] != "completed"
        ):
            raise ValueError("missing completion receipt")
        for row in index["checkpoints"]:
            if row["validation"]:
                add(f"val-{row['epoch']:04d}.json", row["panel_sha"])
    if "replay-index" in catalog:
        replays = read(base / catalog["replay-index"]["path"])
        for mode, rows in replays.items():
            for i, entry in enumerate(rows):
                if (
                    entry["episode"] != i
                    or entry["file"] != f"replays/{mode}/{i:03d}.json.gz"
                ):
                    raise ValueError("replay identity")
                if all_games or (i == 0 and mode == "clean"):
                    add(entry["file"], entry["sha256"])
    if sum((base / name).stat().st_size for name in names) > MAX_BYTES:
        raise ValueError("report larger than export budget")
    return base, dict(
        job=job,
        config=request["config_id"],
        seed=request["seed"],
        config_hash=request["config_hash"],
        git=request["git_commit"],
        artifacts=catalog,
        files=names,
        all_games=all_games,
    )


def capture(root, tag, jobs, *, all_games=True):
    if (
        not NAME.fullmatch(tag)
        or not 1 <= len(jobs) <= 40
        or len(set(jobs)) != len(jobs)
        or not all(JOB.fullmatch(k) for k in jobs)
    ):
        raise ValueError("require a unique bundle tag and explicit job IDs")
    folder = confined(root, "strategy-exports")
    folder.mkdir(mode=0o700, exist_ok=True)
    path = confined(folder, tag + ".zip")
    if path.exists():
        with ZipFile(path) as archive:
            receipt = json.loads(archive.read("index.json"))
            if sorted(receipt) != sorted(jobs) or any(
                value["all_games"] != all_games for value in receipt.values()
            ):
                raise ValueError("tag collision")
        return path
    db = sqlite3.connect((root / "jobs.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        rows = [evidence_files(db, root, j, all_games=all_games) for j in jobs]
    finally:
        db.close()
    if (
        sum((base / k).stat().st_size for base, item in rows for k in item["files"])
        > MAX_BYTES
    ):
        raise ValueError("use a smaller export group")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as fh:
        temp = Path(fh.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for base, report in rows:
                for name in sorted(report["files"]):
                    archive.write(base / name, report["job"] + "/" + name)
            archive.writestr(
                "index.json", json.dumps({r["job"]: r for _, r in rows}, sort_keys=True)
            )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def unpack(path, folder, expected):
    if digest(path) != expected:
        raise ValueError("bundle checksum")
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        info = archive.infolist()
        if sum(r.file_size for r in info) > MAX_BYTES + 8 * 1024**2 or len(
            set(archive.namelist())
        ) != len(info):
            raise ValueError("unbounded or duplicate evidence")
        index = json.loads(archive.read("index.json"))
        for job, r in index.items():
            if (
                not JOB.fullmatch(job)
                or r["job"] != job
                or not r["config"].startswith(ALLOWED)
            ):
                raise ValueError("unregistered experiment")
            dst = confined(folder, job)
            dst.mkdir(exist_ok=True)
            for name, sha in r["files"].items():
                if not ITEM.fullmatch(name):
                    raise ValueError("invalid evidence path")
                target = confined(dst, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if digest(target) != sha:
                        raise ValueError("conflicting local copy")
                    continue
                raw = archive.read(job + "/" + name)
                if hashlib.sha256(raw).hexdigest() != sha:
                    raise ValueError("file checksum")
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as fh:
                    fh.write(raw)
                os.replace(fh.name, target)
            receipt = confined(dst, "evidence.json")
            if receipt.exists() and read(receipt) != r:
                old = read(receipt)
                if {**old, "files": r["files"], "all_games": True} != r or not old[
                    "files"
                ].items() <= r["files"].items():
                    raise ValueError("receipt collision")
            write_json(receipt, r)
    return sorted(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("capture")
    export.add_argument("tag")
    export.add_argument("jobs", nargs="+")
    export.add_argument("--compact", action="store_true")
    verify = sub.add_parser("unpack")
    verify.add_argument("path", type=Path)
    verify.add_argument("sha256")
    verify.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    args = parser.parse_args()
    if args.action == "capture":
        src = capture(ROOT, args.tag, args.jobs, all_games=not args.compact)
        print(src.name, digest(src), src.stat().st_size)
    else:
        print(unpack(args.path, args.folder, args.sha256))
