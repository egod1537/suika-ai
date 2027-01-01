"""One episode per bounded buffer, with an atomic, checksum-verified receipt."""

import hashlib
import json
import os
import zipfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from .regions import extract, pack, pixels
from .schemas import digest
from .transforms import Geometry


def canonical(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf8")


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


@contextmanager
def atomic_file(path):
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, path)


def atomic_json(path, value):
    with atomic_file(path) as stream:
        stream.write(canonical(value))


def read_array(path, storage):
    if storage == "npz":
        with np.load(path, allow_pickle=False) as data:
            return data["frames"]
    if storage == "mmap":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    raise ValueError("unsupported storage")


def write_array(path, storage, array):
    with atomic_file(path) as stream:
        if storage == "mmap":
            np.save(stream, array, allow_pickle=False)
        elif storage == "npz":
            # Fixed ZIP metadata keeps raw bytes identical across scheduling orders.
            with zipfile.ZipFile(
                stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as z:
                with z.open("frames.npy", "w", force_zip64=True) as data:
                    np.lib.format.write_array(data, array, allow_pickle=False)
        else:
            raise ValueError("unsupported storage")


def prepare(provider, task):
    t0 = perf_counter()
    geometry = Geometry(provider.profile, tuple(provider.settings["board_size"]))
    labels = []
    pre = 0.0
    data = None
    for i, snap in enumerate(provider.stream(task["index"], task["windows"])):
        if data is None:
            data = np.empty(
                (provider.info["frames"], pixels(geometry), 3), dtype=np.uint8
            )
        start = perf_counter()
        pack(data[i], extract(snap.rgb, geometry))
        metadata = snap.metadata()
        labels.append(
            {
                k: metadata[k]
                for k in (
                    "tick",
                    "label_tick",
                    "timestamp",
                    "frame_index",
                    "objects",
                    "ui",
                    "provenance",
                )
            }
        )
        pre += perf_counter() - start
    ep = provider.info | {
        "split": task["split"],
        "index": task["index"],
        "ticks": [m["tick"] for m in labels],
    }
    if (
        len(labels) != ep["frames"]
        or ep["seed"] != task["seed"]
        or ep["episode_id"] != task["episode_id"]
    ):
        raise ValueError("wrong episode or frame count")
    stats = provider.timings | {"preprocess": pre, "prepare": perf_counter() - t0}
    return ep, data, labels, stats


def paths(ep, storage):
    stem = f"shards/{ep['episode_id']}"
    return stem + (".npy" if storage == "mmap" else ".npz"), stem + ".json"


def save(root, storage, ep, data, labels, identity):
    root = Path(root)
    name, meta = paths(ep, storage)
    write_array(root / name, storage, data)
    atomic_json(root / meta, labels)
    # Reload both streams before any episode is eligible for recovery.
    if (
        not np.array_equal(data, read_array(root / name, storage))
        or json.loads((root / meta).read_bytes()) != labels
    ):
        raise IOError("failed shard readback")
    checksums = {n: digest(root / n) for n in (name, meta)}
    ep = ep | {"shards": [[name, ep["frames"]]], "labels": meta}
    receipt = {"identity": identity, "episode": ep, "checksums": checksums}
    atomic_json(root.parent / "receipts" / (ep["episode_id"] + ".json"), receipt)
    return receipt


def recover(root, task, storage, identity):
    root = Path(root)
    try:
        r = json.loads(
            (root.parent / "receipts" / (task["episode_id"] + ".json")).read_bytes()
        )
        if r["identity"] != identity or any(
            r["episode"][k] != v for k, v in task.items()
        ):
            return None
        names = paths(task, storage)
        if set(names) != set(r["checksums"]) or any(
            digest(root / n) != r["checksums"][n] for n in names
        ):
            return None
        return r
    except (OSError, ValueError, KeyError, TypeError):
        return None
