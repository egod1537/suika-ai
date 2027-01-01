#!/usr/bin/env python3
"""Write a consistent copy of the live experiment ledger to a mounted volume."""

import argparse
import os
import plistlib
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def backup(source, uuid):
    source = source.resolve(strict=True)
    for volume in sorted(Path("/Volumes").iterdir()):
        if not volume.is_dir() or volume.is_symlink():
            continue
        result = subprocess.run(
            ["/usr/sbin/diskutil", "info", "-plist", str(volume)],
            capture_output=True,
            timeout=8,
        )
        if result.returncode:
            continue
        info = plistlib.loads(result.stdout)
        if (
            info.get("VolumeUUID") == uuid
            and info.get("MountPoint") == str(volume)
            and info.get("Internal") is False
            and info.get("Writable") is True
        ):
            break
    else:
        raise RuntimeError("backup volume is not mounted and writable")
    if source.stat().st_dev == volume.stat().st_dev:
        raise RuntimeError("backup volume is the same as the source")

    root = volume / "Suika-AI"
    target = root / "ledger-backups"
    for directory in (root, target):
        directory.mkdir(mode=0o700, exist_ok=True)
        if (
            directory.is_symlink()
            or directory.stat().st_uid != os.getuid()
            or directory.stat().st_mode & 0o077
        ):
            raise RuntimeError(f"insecure backup directory: {directory}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    with tempfile.TemporaryDirectory(dir=target, prefix=".copy-") as scratch:
        staging = Path(scratch)
        final = (
            target / f"runtime-{stamp}-{staging.name.removeprefix('.copy-')}.sqlite3"
        )
        snapshot = staging / "ledger.sqlite3"
        with (
            closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as live,
            closing(sqlite3.connect(snapshot)) as saved,
        ):
            live.backup(saved, pages=256, sleep=0.1)
            saved.execute("pragma journal_mode=delete")
            if saved.execute("pragma quick_check").fetchall() != [("ok",)]:
                raise RuntimeError("backup integrity check failed")
        with snapshot.open("r+b") as snapshot_file:
            os.fsync(snapshot_file.fileno())
        snapshot.rename(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--volume-uuid", required=True)
    config = parser.parse_args()
    os.umask(0o077)
    print(backup(config.runtime / "jobs.sqlite3", config.volume_uuid))
