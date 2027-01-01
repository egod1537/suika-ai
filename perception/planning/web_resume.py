"""Checkpoint integrity for a bounded batch of browser games."""

import hashlib
import json

from perception.data.schemas import digest, write_json

from .state import seed_for


def checked_json(path, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024**2:
        raise ValueError("missing or invalid game artifact")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("changed game artifact")
    return json.loads(payload)


def validate_pair(row, reference, i):
    if row["episode"] != i or row["seed"] != reference["seed"]:
        raise ValueError("unpaired evaluation")
    if (
        not 0 <= row["length"] <= 2000
        or len(row["commands"]) != row["length"]
        or len(row["actions"]) != row["length"]
    ):
        raise ValueError("incomplete game commands")
    previous = -1
    for a, cmd in zip(row["actions"], row["commands"], strict=True):
        if (
            type(a) is not int
            or not 0 <= a < 512
            or cmd["action"] != a
            or type(cmd["tick"]) is not int
            or cmd["tick"] <= previous
            or (previous == -1 and cmd["tick"] != 0)
        ):
            raise ValueError("invalid game commands")
        previous = cmd["tick"]


def restore(c):
    """Only trust the prefix committed before the stop. A stray tail is never scored."""
    n = c.req.limits.max_episodes
    receipt = c.resume["data"]
    hashes = receipt["episodes"]
    if (
        c.resume["stage"] != "web_rgb"
        or not isinstance(hashes, list)
        or not 0 <= len(hashes) == receipt["next"] <= n
    ):
        raise ValueError("invalid browser checkpoint")
    gt = checked_json(c.path / "gt.json", receipt["reference"])
    if len(gt) != n:
        raise ValueError("incomplete reference")
    for i, record in enumerate(gt):
        seed = seed_for(
            "game", c.options["suite"], c.req.seed, c.options.get("offset", 0) + i
        )
        if record["episode"] != i or record["seed"] != seed:
            raise ValueError("unpaired reference")
    rows = []
    for i, sha in enumerate(hashes):
        row = checked_json(c.path / f"rgb-{i:04}.json", sha)
        validate_pair(row, gt[i], i)
        rows.append(row)
    return gt, rows, list(hashes)


def commit_game(c, row, reference, hashes, reference_hash):
    i = len(hashes)
    validate_pair(row, reference, i)
    path = c.path / f"rgb-{i:04}.json"
    if path.is_symlink():
        raise ValueError("refusing a symlink in the game history")
    if path.exists():
        # A process can die between the two atomic renames. Keep uncommitted
        # work for review and run that same seed again.
        orphan = path.with_suffix(f".uncommitted-{c.iteration}.json")
        if orphan.exists() or orphan.is_symlink() or not path.is_file():
            raise ValueError("ambiguous game artifact")
        path.rename(orphan)
    write_json(path, row)
    completed = [*hashes, digest(path)]
    c.checkpoint(
        "web_rgb", dict(next=i + 1, reference=reference_hash, episodes=completed)
    )
    return completed
