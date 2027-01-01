"""Export just the selections and high-score replays, never optimizer or raw dataset state."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export

from .collect import path_for, unpack
from .design import DATA, HOLD, PUBLIC, allocation, read
from .evaluate import episode, load_record
from .play import record
from .release_fit import rows


def peak(folder, tag):
    test = read(PUBLIC / "grid41-test.json")
    src = PUBLIC / "grid41-test.csv"
    if digest(src) != test["rows_sha256"]:
        raise ValueError("changed test record")
    games = [r for r in rows(src) if r["tag"] == tag]
    if tag not in ("distill2", "distill4", "teacher2", "teacher4") or len(games) != (
        128 if tag.startswith("teacher") else 384
    ):
        raise ValueError("incomplete 41-bin comparison")
    q = test["arms"][tag]
    index, parent = q["peak_index"], q["peak_parent"]
    seed = allocation()["test"][index]
    match = next(
        r for r in games if int(r["parent"]) == parent and int(r["index"]) == index
    )
    if max(int(r["score"]) for r in games) != q["peak"] or int(match["seed"]) != seed:
        raise ValueError("wrong peak game")
    if tag.startswith("teacher"):
        depth = int(tag[-1])
        tape = unpack(path_for(folder, "test", index, depth), test["teacher"])
        g, _ = episode("native28", seed, actions=[z["a"] for z in tape["turns"]])
        g["hold"] = HOLD
        data = {
            "format": "classic-grid41-v1",
            "id": tag,
            "model_sha256": test["teacher"],
            "game": g,
            "hash": digest_obj(g),
        }
    else:
        original = load_record(folder, parent, index, tag, seed, test["assignment"])[
            "game"
        ]
        data = record(folder / "students", "d" + tag[-1] + "-" + str(parent), seed)
        g = data["game"]
        if any(g[k] != original[k] for k in g if k != "hold"):
            raise ValueError("standalone actor did not reproduce evaluated trace")
    if (
        g["score"] != q["peak"]
        or g["censored"]
        or digest_obj(g["actions"]) != match["action_hash"]
        or digest_obj(g["tokens"]) != match["token_hash"]
        or g["final"] != match["final"]
    ):
        raise ValueError("different trajectory")
    return data | {
        "panel_index": index,
        "selection": "maximum within "
        + tag
        + " across "
        + str(len(games))
        + " episodes",
    }


def deliver(folder, output):
    doc = read(PUBLIC / "grid41-models.json")
    if output.exists():
        raise FileExistsError("pick a fresh export destination")
    expected = {}
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=5) as f:
        for row in doc["models"]["policies"]:
            name = row["meta"]["id"]
            path = folder / "students" / name / "policy.pt"
            if digest(path) != row["sha256"]:
                raise ValueError("changed student")
            dest = name + "/policy.pt"
            expected[dest] = row["sha256"]
            f.write(path, dest)
        for k in (
            "grid41-models.json",
            "grid41-test.json",
            "grid41-test.csv",
            "GRID41.md",
        ):
            expected[k] = digest(PUBLIC / k)
            f.write(PUBLIC / k, k)
        f.writestr("sha256.json", json.dumps(expected, indent=2))
        f.writestr(
            "README.txt",
            "suika-ai / Classic 41\n\nExtract this archive. In the matching repository's perception directory, run\npython -m planning.grid41.play PATH_TO_EXTRACTED_FOLDER --name d4-101041 --seed 41882\n\nThe runner verifies each policy against docs/research/v01/grid41-models.json. Requires the Classic simulator and the Python study dependencies. d2 and d4 designate the depth of the imitation target. Neither student searches at inference.\n",
        )
    with ZipFile(output) as f:
        if {
            k: hashlib.sha256(f.read(k)).hexdigest() for k in expected
        } != expected or f.testzip() is not None:
            raise ValueError("corrupt export")
    print(output.name, output.stat().st_size, digest(output))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=DATA)
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for name in ("distill2", "distill4", "teacher2", "teacher4"):
        export(PUBLIC / ("grid41-peak-" + name + ".json"), peak(args.folder, name))
    if args.archive:
        deliver(args.folder, args.archive)
