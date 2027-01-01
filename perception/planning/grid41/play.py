"""Load one self-contained public 41-bin policy and play without a search engine."""

import argparse
from pathlib import Path

import torch

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import write_json
from planning.spatial.selected import desktop

from .actor import load
from .design import HOLD, LIMIT, PUBLIC, read, world


def open_student(folder, name):
    """Trust the published hash, never a checksum bundled with unverified model bytes."""
    records = read(PUBLIC / "grid41-models.json")
    candidates = {r["meta"]["id"]: r for r in records["models"]["policies"]}
    if name not in candidates:
        raise ValueError("unknown student")
    ref = candidates[name]
    net, meta = load(folder / name / "policy.pt", ref["sha256"])
    if (
        meta["id"] != name
        or meta["epoch"] != ref["epoch"]
        or meta["signature"] != ref["meta"]["signature"]
    ):
        raise ValueError("wrong policy metadata")
    return net, ref


def play(net, seed):
    env, p = world()
    obs, _ = env.reset(seed)
    actions, tokens = [], []
    clears = births = 0
    while not env.is_finished():
        a = net.action(obs)
        if not obs["action_mask"][a] or len(actions) >= LIMIT:
            raise ValueError("illegal student move")
        actions.append(a)
        tokens.append(int(obs["global"][: p.S].argmax()))
        result = desktop(env, p, a, HOLD)
        clears += result["clear"]
        births += result["birth"]
        if not env.is_finished():
            obs = env.observe()
    return {
        "seed": seed,
        "score": env.score,
        "actions": actions,
        "tokens": tokens,
        "hold": HOLD,
        "drops": len(actions),
        "births": int(births),
        "clears": int(clears),
        "ticks": result["tick"],
        "final": env.state_hash(),
        "censored": int(env.is_truncated()),
    }


def record(folder, name, seed):
    net, ref = open_student(folder, name)
    game = play(net, seed)
    return {
        "format": "classic-grid41-v1",
        "id": name,
        "model_sha256": ref["sha256"],
        "game": game,
        "hash": digest_obj(game),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--name", default="d4-101041")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    result = record(args.folder, args.name, args.seed)
    if args.save is not None:
        if args.save.exists():
            raise FileExistsError("refusing to replace a previous replay")
        write_json(args.save, result)
    print({k: v for k, v in result["game"].items() if k not in ("actions", "tokens")})
