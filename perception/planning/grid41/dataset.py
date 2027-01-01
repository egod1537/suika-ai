"""Export static public inputs and separate training targets from verified games."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import FOLDER
from perception.data.schemas import digest, write_json
from planning.long_horizon.public_records import table
from planning.policy import load_actor

from . import actor
from .collect import path_for, replay, unpack
from .design import DATA, ROOT, allocation, grid, identity, plan, read, world

FIT = FOLDER / "grid41_fit.json"
PARTS = ("train", "validation")
DEPTHS = (2, 4)


def source(parent):
    m = next((r for r in plan()["init"] if r["s"] == parent), None)
    if not m:
        raise ValueError("unexpected parent")
    path = ROOT / "runtime/spatial/campaign" / m["j"] / "actor.weights.pt"
    return load_actor(path, m["hash"]).eval().requires_grad_(False)


def parents():
    coords = grid(world()[0])
    actors = {m["s"]: actor.resample(source(m["s"]), coords) for m in plan()["init"]}
    specs = [a.spec for a in actors.values()]
    if not all(u == specs[0] for u in specs):
        raise ValueError("incompatible backbones")
    return actors


def targets(r):
    """Scores outside the second-ply beam are unavailable, not zero rewards."""
    ret = {"one": r["one"], "a2": r["two"], "a4": r["a"]}
    for depth, column in ((2, 2), (4, 3)):
        q = np.full(41, -np.inf, dtype=np.float32)
        for row in r["deep"]:
            q[row[0]] = row[column]
        if not r["deep"]:
            q[:] = r["one"]
        if not np.isfinite(q[ret[f"a{depth}"]]):
            raise ValueError("missing teacher target")
        ret[f"q{depth}"] = q
    return ret


@torch.inference_mode()
def features(actors, observations):
    b = actor.batch(observations)
    first = next(iter(actors.values()))
    static = actor.static_features(first, b)
    priors = [actor.add_prior(a, b, static)[:, :, -1] for a in actors.values()]
    values = torch.cat([static, torch.stack(priors, dim=-1)], -1).contiguous()
    if values.shape != (len(observations), 41, 53) or not torch.isfinite(values).all():
        raise ValueError("non-finite public features")
    return values.numpy()


def code_hash():
    files = [Path(actor.__file__), Path(__file__), ROOT / "planning/policy.py", FIT]
    return digest_obj([f.read_text(encoding="utf8") for f in files])


def game_block(path, sig, seed, actors):
    game = unpack(path, sig)
    obs, ys = [], []

    def ingest(ob, r):
        obs.append(ob)
        ys.append(targets(r))

    summary = replay(game, seed, 4, ingest)
    x = np.concatenate(
        [
            features(actors, obs[start : start + 128])
            for start in range(0, len(obs), 128)
        ]
    )
    del summary["actions"]
    del summary["tokens"]
    calls = summary.pop("calls")
    summary.update({f"calls{i + 1}": x for i, x in enumerate(calls)})
    y = {
        k: np.asarray(
            [q[k] for q in ys], dtype=np.int64 if k.startswith("a") else np.float32
        )
        for k in ys[0]
    }
    return summary, {"x": x, **y}


def block(folder, part, start, count, actors, sig):
    if part not in PARTS:
        raise ValueError("test games cannot enter training data")
    group = allocation()[part]
    if not 0 <= start < start + count <= len(group):
        raise ValueError("incomplete block")
    area = folder / "public-features" / part
    area.mkdir(parents=True, exist_ok=True)
    dest = area / f"{start:04d}.npz"
    receipt = dest.with_suffix(".json")
    paths = [path_for(folder, part, i, 4) for i in range(start, start + count)]
    pins = {
        "split": part,
        "start": start,
        "code": code_hash(),
        "teacher": sig,
        "sources": [digest(f) for f in paths],
    }
    if receipt.exists():
        item = read(receipt)
        if item["inputs"] != pins or item["sha256"] != digest(dest):
            raise ValueError("stale feature block")
        return item
    data = [
        game_block(path, sig, group[i], actors) for i, path in enumerate(paths, start)
    ]
    all_rows = {k: np.concatenate([q[1][k] for q in data]) for k in data[0][1]}
    tmp = dest.with_suffix(f".{os.getpid()}.part")
    with tmp.open("xb") as f:
        np.savez(f, **all_rows)
    tmp.replace(dest)
    meta = {"inputs": pins, "sha256": digest(dest), "games": [q[0] for q in data]}
    write_json(receipt, meta)
    return meta


def build(folder, exe):
    torch.set_num_threads(1)
    actors = parents()
    sig = identity(exe)
    meta = {"teacher": sig, "code": code_hash(), "models": list(actors), "parts": {}}
    rows = []
    for tag in PARTS:
        seeds = allocation()[tag]
        blocks = []
        for i in range(0, len(seeds), 16):
            item = block(folder, tag, i, min(16, len(seeds) - i), actors, sig)
            if [g["seed"] for g in item["games"]] != seeds[i : i + 16]:
                raise ValueError("wrong partition")
            rows.extend(
                {"split": tag, "index": i + k, **r} for k, r in enumerate(item["games"])
            )
            blocks.append({k: item[k] for k in ("inputs", "sha256")})
            print(
                tag,
                i + len(item["games"]),
                len(seeds),
                sum(g["drops"] for g in rows),
                flush=True,
            )
        meta["parts"][tag] = blocks
    csv = folder / "public-features/collection.csv"
    csv.write_text(table(tuple(rows[0]), rows), encoding="utf8", newline="\n")
    meta["collection"] = digest(csv)
    write_json(csv.with_suffix(".json"), meta)


def dataset(folder, part):
    if part not in PARTS:
        raise ValueError("unavailable training partition")
    area = folder / "public-features"
    meta = read(area / "collection.json")
    if (
        meta["collection"] != digest(area / "collection.csv")
        or meta["code"] != code_hash()
        or meta["models"] != [r["s"] for r in plan()["init"]]
    ):
        raise ValueError("changed collection")
    ys = []
    seeds = allocation()[part]
    if len(meta["parts"][part]) * 16 != len(seeds):
        raise ValueError("missing feature block")
    for i, record in enumerate(meta["parts"][part]):
        f = area / part / f"{i * 16:04d}.npz"
        if (
            record["inputs"]["start"] != 16 * i
            or record["inputs"]["split"] != part
            or digest(f) != record["sha256"]
        ):
            raise ValueError("changed training matrix")
        with np.load(f, allow_pickle=False) as arrays:
            ys.append(dict(arrays))
    return {k: torch.from_numpy(np.concatenate([row[k] for row in ys])) for k in ys[0]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable", type=Path)
    ap.add_argument("--folder", type=Path, default=DATA)
    args = ap.parse_args()
    build(args.folder, args.executable)
