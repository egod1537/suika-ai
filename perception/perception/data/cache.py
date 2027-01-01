"""Derived read-only cache, keyed by immutable manifest, split and resize recipe."""

import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from ..locking import exclusive
from .regions import Regions
from .schemas import digest
from .shards import atomic_json, fingerprint

UI_NETWORK = (96, 32)


def resize(rgb, size):
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))


class RegionCache:
    def __init__(self, dataset, split, root, progress=None, bounded=False):
        import json

        self.offsets = {}
        count = 0
        for ep in dataset.episodes:
            self.offsets[ep["index"]] = count
            count += ep["frames"]
        self.w, self.h = dataset.geometry.box[2:]
        self.array = None
        self.bounded = bounded
        self.data_start = None
        spec = dict(
            manifest=dataset.hash,
            split=split,
            board=[self.w, self.h],
            ui=list(UI_NETWORK),
            frames=count,
            recipe="bilinear-v1",
        )
        key = fingerprint(spec)
        folder = Path(root)
        if folder.resolve().is_relative_to(dataset.root.resolve()):
            raise ValueError("cache must stay outside sealed dataset")
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{key}.npy"
        receipt = self.path.with_suffix(".json")
        self.shape = (count, self.w * self.h + 4 * UI_NETWORK[0] * UI_NETWORK[1], 3)
        with exclusive(folder / f"{key}.lock"):
            if self.path.exists() and receipt.exists():
                record = json.loads(receipt.read_bytes())
                if record["spec"] != spec or digest(self.path) != record["sha256"]:
                    raise ValueError("derived data cache checksum mismatch")
                return
            if (
                shutil.disk_usage(folder).free
                < 20 * 1024**3 + int(np.prod(self.shape)) + 512 * 1024**2
            ):
                raise OSError("low_disk")
            partial = self.path.with_suffix(".partial")
            # Stream NPY rows during construction. Do not pin a writable map of the entire dataset.
            with partial.open("wb") as f:
                np.lib.format.write_array_header_2_0(
                    f, dict(descr="|u1", fortran_order=False, shape=self.shape)
                )
                for ep in dataset.episodes:
                    if progress:
                        progress()
                    for i in range(ep["frames"]):
                        frame, _ = dataset.frame(ep, i)
                        f.write(resize(frame.board, (self.w, self.h)).tobytes())
                        for ui in frame.ui:
                            f.write(resize(ui, UI_NETWORK).tobytes())
                f.flush()
                os.fsync(f.fileno())
            os.replace(partial, self.path)
            atomic_json(receipt, dict(spec=spec, sha256=digest(self.path)))

    def __getstate__(self):
        return {**vars(self), "array": None, "data_start": None}

    def get(self, ep, i):
        if self.data_start is None:
            array = np.load(self.path, mmap_mode="r", allow_pickle=False)
            if array.shape != self.shape or array.dtype != np.uint8:
                raise ValueError("invalid cache")
            self.data_start = array.offset
            if not self.bounded:
                self.array = array
        idx = self.offsets[ep] + i
        if self.bounded:
            count = self.shape[1] * 3
            with self.path.open("rb") as f:
                f.seek(self.data_start + idx * count)
                row = np.frombuffer(f.read(count), dtype=np.uint8).reshape(
                    self.shape[1:]
                )
        else:
            row = self.array[idx]
        return Regions(
            row[: self.w * self.h].reshape(self.h, self.w, 3),
            row[self.w * self.h :].reshape(4, UI_NETWORK[1], UI_NETWORK[0], 3),
        )
