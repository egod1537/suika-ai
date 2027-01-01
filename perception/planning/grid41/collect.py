"""Collect immutable per-game teacher traces. Replay before accepting a game."""

import argparse
import gzip
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from planning.parallel import bounded, workers
from planning.spatial.selected import desktop
from planning.state import validate_observation
from planning.teacher_data import training_observation

from .design import (
    BINS,
    CAP,
    DATA,
    HOLD,
    LIMIT,
    PROFILE,
    allocation,
    grid,
    identity,
    world,
)


def validate_row(r, depth):
    one = np.asarray(r["one"], dtype=float)
    deep = r["deep"]
    if (
        one.shape != (BINS,)
        or not np.isfinite(one).all()
        or depth not in CAP
        or len(deep) > 3
        or any(
            type(r[k]) is not int or r[k] not in range(5) for k in ("current", "next")
        )
        or type(r["a"]) is not int
        or type(r["two"]) is not int
    ):
        raise ValueError("bad first ply")
    order = np.argsort(-one, kind="stable").tolist()
    selected = []
    for i in order:
        if one[i] < -1e5 or len(selected) == 3:
            break
        if not selected or abs(one[i] - one[selected[-1]]) >= 1e-6:
            selected.append(i)
    if [x[0] for x in deep] != selected or any(
        len(x) != 4 or x[1] not in range(BINS) or not np.isfinite(x).all() for x in deep
    ):
        raise ValueError("bad beam")

    def best(column):
        return max(deep, key=lambda x: x[column])[0] if deep else order[0]

    if (
        best(2) != r["two"]
        or best(3) != r["a"]
        or depth == 2
        and any(x[2] != x[3] for x in deep)
        or (not selected) != r["predicted_end"]
        or r["predicted_points"] < 0
    ):
        raise ValueError("different teacher decision")
    a, b, c, d = r["calls"]
    if (
        a != BINS
        or b != 10 * len(deep)
        or not 0 <= c <= 15 * len(deep)
        or c % 15
        or d % 10
        or not 0 <= d <= 10 * (c // 3)
        or depth == 2
        and (c or d)
        or depth == 4
        and c != 15 * sum(q[2] > -1e5 for q in deep)
        or a + b + c + d > CAP[depth]
    ):
        raise ValueError("wrong search budget")


def replay(game, seed, depth, consume=None):
    rows = game["turns"]
    if (
        game["seed"] != seed
        or game["depth"] != depth
        or game["hold"] != HOLD
        or game["bins"] != BINS
        or game["cap"] != max(CAP.values())
        or not 1 <= len(rows) <= LIMIT
        or game["seconds"] <= 0
        or not math.isfinite(game["seconds"])
        or game["end"] not in ("danger_line", "max_turns")
    ):
        raise ValueError("unexpected game")
    w, p = world()
    if not np.array_equal(grid(w), game["x"]):
        raise ValueError("changed action grid")
    w.reset(seed)
    chosen = []
    tokens = []
    points = 0
    births = clears = errors = wrong_end = 0
    for i, r in enumerate(rows):
        validate_row(r, depth)
        ob = validate_observation(w.observe(), p)
        cur, preview = int(ob["global"][:5].argmax()), int(ob["global"][5:10].argmax())
        if (
            r["before"] != w.state_hash()
            or (cur, preview) != (r["current"], r["next"])
            or i
            and cur != rows[i - 1]["next"]
        ):
            raise ValueError("wrong pre-drop state or visible queue")
        if consume is not None:
            consume(training_observation(ob), r)
        out = desktop(w, p, r["a"], HOLD)
        if (
            out["score"] != r["score"]
            or out["tick"] != r["tick"]
            or out["terminal"] != (game["end"] == "danger_line" and i + 1 == len(rows))
            or out["truncated"] != (game["end"] == "max_turns" and i + 1 == len(rows))
        ):
            raise ValueError("different replay after drop")
        points += out["gain"]
        births += out["birth"]
        clears += out["clear"]
        errors += int(r["predicted_points"] != out["gain"])
        wrong_end += int(r["predicted_end"] != w.is_finished())
        chosen.append(r["a"])
        tokens.append(cur)
    if (
        not w.is_finished()
        or w.state_hash() != game["final"]
        or points != game["score"]
    ):
        raise ValueError("different final state")
    return {
        "seed": seed,
        "drops": len(rows),
        "score": points,
        "watermelons": int(births),
        "clears": int(clears),
        "ticks": rows[-1]["tick"],
        "censored": int(w.is_truncated()),
        "tokens": tokens,
        "actions": chosen,
        "changed": sum(r["a"] != r["two"] for r in rows),
        "wrong_reward": errors,
        "wrong_end": wrong_end,
        "calls": np.sum([r["calls"] for r in rows], axis=0).tolist(),
        "seconds": game["seconds"],
        "final": game["final"],
    }


def path_for(folder, part, i, depth):
    return folder / f"teacher{depth}" / part / f"{i:04d}.json.gz"


def unpack(path, sig):
    raw = json.loads(gzip.decompress(path.read_bytes()))
    if raw["signature"] != sig or digest_obj(raw["game"]) != raw["hash"]:
        raise ValueError("mismatched teacher artifact")
    return raw["game"]


def collect(task):
    folder, part, i, depth, seed, executable, sig = task
    dst = path_for(folder, part, i, depth)
    if dst.exists():
        g = unpack(dst, sig)
        replay(g, seed, depth)
        return i
    data = subprocess.run(
        [str(executable), str(PROFILE), str(seed), str(depth), str(LIMIT)],
        capture_output=True,
        timeout=2400,
        check=True,
    )
    g = json.loads(data.stdout)
    replay(g, seed, depth)
    item = {"signature": sig, "hash": digest_obj(g), "game": g}
    payload = json.dumps(item, separators=(",", ":"), allow_nan=False).encode()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".{os.getpid()}.partial")
    tmp.write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
    if dst.exists():
        raise RuntimeError("duplicate writer")
    tmp.replace(dst)
    return i


def tasks(folder, executable, parts):
    sig = identity(executable)
    seeds = allocation()
    return [
        (folder, part, i, depth, seed, executable, sig)
        for part in parts
        for i, seed in enumerate(seeds[part])
        for depth in ((2, 4) if part == "test" else (4,))
    ]


def execute(queue, n):
    started = time.monotonic()
    with workers(n, force=True) as pool:
        for count, _ in enumerate(bounded(pool, collect, queue, n), 1):
            print(count, len(queue), round(time.monotonic() - started), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    ap.add_argument("--folder", type=Path, default=DATA)
    opts = ap.parse_args()
    execute(
        tasks(
            opts.folder, opts.executable.resolve(strict=True), ["train", "validation"]
        ),
        opts.workers,
    )
