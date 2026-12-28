"""Record and verify seed/action replays as JSONL."""

import argparse
import json
import random
from pathlib import Path

from . import Simulator, build_info

VERSION = 1


def _header(env, seed):
    return {
        "replay_version": VERSION,
        "config_hash": env.config_hash,
        "seed": seed,
        "engine": build_info()["engine"],
        "build": build_info()["build"],
    }


def decision_row(env, action, result):
    _, reward, terminated, truncated, info = result
    return {
        "turn": info["turn"],
        "action": action,
        "ticks": info["physics_ticks"],
        "reward": reward,
        "score": info["score"],
        "merge_events": info["merge_events"],
        "termination_reason": info["termination_reason"],
        "decision_timeout": info["decision_timeout"],
        "terminated": terminated,
        "truncated": truncated,
        "state_hash": env.state_hash(),
    }


def record(path, env, seed, actions):
    """Record one episode or episode prefix and return the number of recorded turns."""
    env.reset(seed=seed)
    turns = 0
    with Path(path).open("w", encoding="utf-8") as output:
        print(json.dumps(_header(env, seed), separators=(",", ":")), file=output)
        for action in actions:
            row = decision_row(env, action, env.step(action))
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=output)
            turns += 1
            if env.is_finished():
                break
    return turns


def parse(lines, env):
    rows = [json.loads(line) for line in lines if line.strip()]
    if not rows or not isinstance(rows[0], dict):
        raise ValueError("missing replay header")
    header = rows[0]
    seed = header.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid replay seed")
    for key, value in _header(env, seed).items():
        if header.get(key) != value:
            raise ValueError(f"incompatible replay {key}")
    for turn, row in enumerate(rows[1:], 1):
        if (not isinstance(row, dict) or row.get("turn") != turn
                or type(row.get("action")) is not int
                or not 0 <= row["action"] < env.schema()["actions"]):
            raise ValueError(f"invalid replay row at turn {turn}")
    return seed, rows[1:]


def load(path, env):
    with Path(path).open(encoding="utf-8-sig") as source:
        return parse(source, env)


def check_decision(env, row, result):
    actual = decision_row(env, row["action"], result)
    if actual != row:
        fields = sorted(key for key in row.keys() | actual.keys() if row.get(key) != actual.get(key))
        raise ValueError(f"replay diverged at turn {actual['turn']} ({', '.join(fields)})")


def verify(path, env):
    seed, rows = load(path, env)
    env.reset(seed=seed)
    for row in rows:
        check_decision(env, row, env.step(row["action"]))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--debug-events", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("record")
    write.add_argument("path", type=Path)
    write.add_argument("--seed", type=int, default=42)
    write.add_argument("--steps", type=int, default=100)
    write.add_argument("--actions", type=int, nargs="+")
    read = sub.add_parser("verify")
    read.add_argument("path", type=Path)
    args = parser.parse_args()
    env = Simulator(args.config, debug_events=True if args.debug_events else None)
    try:
        if args.command == "record":
            rng = random.Random(args.seed)
            actions = args.actions
            if actions is None:
                actions = (rng.randrange(env.schema()["actions"]) for _ in range(args.steps))
            turns = record(args.path, env, args.seed, actions)
        else:
            turns = verify(args.path, env)
    except (ValueError, RuntimeError, IndexError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.command}: {turns} turns")


if __name__ == "__main__":
    main()
