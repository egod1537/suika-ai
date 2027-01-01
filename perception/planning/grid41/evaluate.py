"""One independent paired test. Verify the six validation selections first."""

import argparse
import gzip
import json
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import torch

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers
from planning.policy import distribution
from planning.spatial.selected import desktop
from planning.spatial.stages import StageLedger

from . import actor
from .collect import execute, tasks
from .dataset import DEPTHS, source
from .design import (
    BINS,
    DATA,
    HOLD,
    LIMIT,
    NEAREST,
    allocation,
    grid,
    identity,
    plan,
    read,
    world,
)
from .fit import manifest

# (Number of physical bins, additional hold ticks).
MODES = {
    "prior512": (512, 16),
    "mask41": (512, 16),
    "native16": (BINS, 16),
    "native28": (BINS, HOLD),
    "distill2": (BINS, HOLD),
    "distill4": (BINS, HOLD),
}


def validate_frozen(folder, executable):
    doc = read(folder / "students/frozen.json")
    provenance = manifest(folder)
    if doc["inputs"] != provenance or read(folder / "public-features/collection.json")[
        "teacher"
    ] != identity(executable):
        raise ValueError("different training inputs or teacher")
    parents = [p["s"] for p in plan()["init"]]
    labels = [f"d{d}-{s}" for s in parents for d in DEPTHS]
    if [q["meta"]["id"] for q in doc["policies"]] != labels:
        raise ValueError("incomplete frozen students")
    for record in doc["policies"]:
        meta = record["meta"]
        loc = folder / "students" / meta["id"]
        saved = read(loc / "selection.json")
        val = min(saved["history"], key=lambda q: q["loss"])
        if (
            digest_obj(provenance) != meta["signature"]
            or record != {k: v for k, v in saved.items() if k != "history"}
            or val["epoch"] != record["epoch"]
            or val["loss"] != record["validation"]["loss"]
            or digest(loc / "policy.pt") != record["sha256"]
        ):
            raise ValueError("different student selection")
    return digest_obj(doc)


def lock(folder, executable):
    signature = {
        "models": validate_frozen(folder, executable),
        "modes": {k: list(v) for k, v in MODES.items()},
        "definition": digest_obj(Path(__file__).read_text(encoding="utf8")),
        "test": allocation()["test"],
        "teacher": identity(executable),
    }
    path = folder / "comparison/assignment.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists() and read(path) != signature:
        raise ValueError("changed test assignment")
    if not path.exists():
        write_json(path, signature)
    return digest_obj(signature)


@lru_cache(maxsize=18)
def network(folder, tag, parent):
    if tag.startswith("distill"):
        name = "d" + tag[-1] + "-" + str(parent)
        spec = next(
            r
            for r in read(folder / "students/frozen.json")["policies"]
            if r["meta"]["id"] == name
        )
        net, meta = actor.load(folder / "students" / name / "policy.pt", spec["sha256"])
        if (
            any(meta[k] != v for k, v in spec["meta"].items())
            or meta["epoch"] != spec["epoch"]
        ):
            raise ValueError("incorrect neural controller")
        return net
    base = source(parent)
    if MODES[tag][0] == 41:
        return actor.resample(base, grid(world()[0]))
    return base


@torch.inference_mode()
def action(model, tag, ob):
    b = actor.batch([ob])
    raw = model(b)[0]
    if (
        raw.shape != (MODES[tag][0],)
        or not torch.isfinite(raw).all()
        or not b["action_mask"].all()
    ):
        raise ValueError("illegal action logits")
    if tag == "mask41":
        keep = torch.zeros_like(b["action_mask"])
        keep[0, list(NEAREST)] = True
    else:
        keep = b["action_mask"]
    # Apply the same masked-softmax tie convention as the original PPO evaluator.
    if tag.startswith("distill"):
        return int(raw.argmax())
    return int(distribution(raw[None], keep)[0][0].argmax())


def episode(tag, seed, model=None, *, actions=None):
    """Actual episode or audit pass. Only the inference call consumes a public frame."""
    if (model is None) == (actions is None):
        raise ValueError("choose exactly one of policy or tape")
    width, hold = MODES[tag]
    env, p = world(width)
    ob, _ = env.reset(seed)
    book = StageLedger()
    if model is not None:
        for _ in range(3):
            action(model, tag, ob)
    tokens, trace, ns = [], [], []
    first = env.state_hash()
    preview = None
    while not env.is_finished():
        if len(trace) >= LIMIT:
            raise ValueError("missing episode cap")
        now = int(ob["global"][: p.S].argmax())
        if preview is not None and now != preview:
            raise ValueError("queue changed")
        tokens.append(now)
        preview = int(ob["global"][p.S : 2 * p.S].argmax())
        if actions is not None:
            if len(trace) >= len(actions):
                raise ValueError("incomplete trace")
            a = actions[len(trace)]
        else:
            start = time.perf_counter_ns()
            a = action(model, tag, ob)
            ns.append(time.perf_counter_ns() - start)
        if (
            type(a) is not int
            or a not in range(width)
            or not ob["action_mask"][a]
            or tag == "mask41"
            and a not in NEAREST
        ):
            raise ValueError("action outside the declared grid")
        step = desktop(env, p, a, hold)
        trace.append(a)
        book.step(now, step["events"], live=not env.is_finished())
        if not env.is_finished():
            ob = env.observe()
    if (
        book.points != env.score
        or book.turn != len(trace)
        or actions is not None
        and actions != trace
        or any(n <= 0 or not math.isfinite(n) for n in ns)
    ):
        raise ValueError("invalid score, cost or replay")
    return {
        "seed": seed,
        "actions": trace,
        "tokens": tokens,
        "initial": first,
        "final": env.state_hash(),
        "score": env.score,
        "drops": len(trace),
        "ticks": step["tick"],
        "censored": int(env.is_truncated()),
        "births": len(book.births),
        "clears": len(book.clears),
        "live_mass": book.live_mass,
        **{k + "_live": int(k in book.eligible) for k in ("W", "WM", "WW")},
        **{k + "_held": int(k in book.held) for k in ("W", "WM")},
    }, ns


def receipt(folder, parent, i, tag):
    return folder / "comparison" / tag / str(parent) / f"{i:03d}.json.gz"


def load_record(folder, parent, i, tag, seed, sig):
    obj = json.loads(gzip.decompress(receipt(folder, parent, i, tag).read_bytes()))
    if (
        obj["id"] != [sig, parent, i, tag]
        or obj["game"]["seed"] != seed
        or digest_obj([obj["id"], obj["game"], obj["ns"]]) != obj["hash"]
        or len(obj["ns"]) != obj["game"]["drops"]
        or any(type(n) is not int or n <= 0 for n in obj["ns"])
    ):
        raise ValueError("different policy game or latency")
    return obj


def run(args):
    folder, parent, i, tag, seed, sig = args
    torch.set_num_threads(1)
    path = receipt(folder, parent, i, tag)
    if not path.exists():
        g, ns = episode(tag, seed, network(folder, tag, parent))
        key = [sig, parent, i, tag]
        record = {"id": key, "game": g, "ns": ns, "hash": digest_obj([key, g, ns])}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(
            gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0)
        )
        if path.exists():
            raise RuntimeError("duplicate writer")
        tmp.replace(path)
    load_record(folder, parent, i, tag, seed, sig)
    return i


def evaluate(folder, exe, n, mode):
    sig = lock(folder, exe)
    if mode in ("students", "both"):
        arms = list(MODES)
        queue = []
        for i, s in enumerate(allocation()["test"]):
            for q in plan()["init"]:
                # Rotate the order across environments so that every arm sees all positions.
                offset = i % len(arms)
                for tag in arms[offset:] + arms[:offset]:
                    queue.append((folder, q["s"], i, tag, s, sig))
        start = time.monotonic()
        with workers(n, force=True) as pool:
            for j, _ in enumerate(bounded(pool, run, queue, n), 1):
                if j % 36 == 0 or j == len(queue):
                    print(j, len(queue), round(time.monotonic() - start), flush=True)
    if mode in ("teachers", "both"):
        execute(tasks(folder, exe, ["test"]), n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--folder", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--mode", choices=("students", "teachers", "both"), default="both"
    )
    args = parser.parse_args()
    evaluate(args.folder, args.executable.resolve(strict=True), args.workers, args.mode)
