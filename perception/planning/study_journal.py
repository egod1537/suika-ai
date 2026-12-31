"""Tie append-only study logs to saved rollout boundaries during recovery."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


class RolloutJournal:
    """Keep interrupted bytes under attempts, and train only on committed versions."""

    names = ("epochs.jsonl", "training-cycles.jsonl")

    def __init__(self, root, attempt, saved=None):
        self.readers = {}
        self.offsets = {}
        # Verify every committed prefix before changing a file in the run.
        if saved is not None and set(saved) != set(self.names):
            raise ValueError("unknown training journals")
        for name in self.names:
            path = root / name
            if path.is_symlink():
                raise ValueError("invalid journal path")
            if saved is None:
                if path.exists() and path.stat().st_size:
                    raise ValueError("nonempty new training journal")
                path.touch(exist_ok=True)
            if not path.is_file():
                raise ValueError("missing training journal")
            record = saved[name] if saved is not None else None
            if saved is not None and (
                not isinstance(record, dict) or set(record) != {"end", "sha"}
            ):
                raise ValueError("missing journal marker")
            end = record["end"] if record is not None else 0
            if type(end) is not int or not 0 <= end <= path.stat().st_size:
                raise ValueError("incomplete training journal")
            self.offsets[path] = 0
            self.readers[path] = hashlib.sha256()
            self._advance(path, end)
            if record is not None and self.readers[path].hexdigest() != record["sha"]:
                raise ValueError("committed training journal differs")
        for path, end in self.offsets.items():
            if path.stat().st_size > end:
                self._archive(path, end, attempt)

    def _advance(self, path, end):
        start = self.offsets[path]
        if end < start:
            raise ValueError("short training journal")
        if end == start:
            return
        h = self.readers[path].copy()
        with path.open("rb") as f:
            f.seek(start)
            while f.tell() < end:
                chunk = f.read(min(1 << 20, end - f.tell()))
                if not chunk:
                    raise ValueError("truncated training journal")
                h.update(chunk)
            if not chunk.endswith(b"\n"):
                raise ValueError("incomplete training record")
        self.readers[path] = h
        self.offsets[path] = end

    def _archive(self, path, end, attempt):
        if type(attempt) is not int or attempt < 2:
            raise ValueError("missing previous attempt")
        folder = path.parent / "attempts" / str(attempt - 1)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Never edit the old stream. Link the entire attempt into the private
        # archive before atomically installing a verified prefix for the new one.
        dest = folder / path.name
        if folder.is_symlink() or folder.parent.is_symlink():
            raise ValueError("invalid journal archive")
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as out, path.open("rb") as src:
                check = hashlib.sha256()
                while src.tell() < end:
                    chunk = src.read(min(1 << 20, end - src.tell()))
                    if not chunk:
                        raise ValueError("short recovery prefix")
                    check.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            if check.digest() != self.readers[path].digest():
                raise ValueError("recovery prefix changed")
            os.link(path, dest)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def marker(self):
        marker = {}
        for path in self.readers:
            end = path.stat().st_size
            self._advance(path, end)
            marker[path.name] = dict(end=end, sha=self.readers[path].hexdigest())
        return marker
