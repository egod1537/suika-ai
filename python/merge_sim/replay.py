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
        "engine": env.engine,
        "build": build_info()["build"],
    }


def decision_row(env, action, result, *, positioned=False):
    _, reward, terminated, truncated, info = result
    row = {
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
    if positioned:
        row["position"] = env.render_state()["drop_x"]
    if "frame_steps" in info:
        row["frame_steps"] = info["frame_steps"]
    return row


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
    board_width = env.render_state()["board_width"]
    for turn, row in enumerate(rows[1:], 1):
        if (not isinstance(row, dict) or row.get("turn") != turn
                or type(row.get("action")) is not int
                or not 0 <= row["action"] < env.schema()["actions"]
                or type(row.get("ticks")) is not int or row["ticks"] < 0):
            raise ValueError(f"invalid replay row at turn {turn}")
        if "position" in row:
            x = row["position"]
            if type(x) not in (float, int) or not 0 <= x <= board_width:
                raise ValueError(f"invalid replay position at turn {turn}")
        if "frame_steps" in row:
            frames = row["frame_steps"]
            if not env.is_classic or "position" not in row or not isinstance(frames, list) or not frames:
                raise ValueError(f"invalid frame steps at turn {turn}")
            end = 0
            for frame in frames:
                if (not isinstance(frame, list) or len(frame) != 2 or any(type(x) is not int for x in frame)
                        or frame[0] < end or not 2 <= frame[1] <= (env.physics_hz + 2) // 3
                        or frame[0] + frame[1] > row["ticks"]):
                    raise ValueError(f"invalid frame range at turn {turn}")
                end = frame[0] + frame[1]
    return seed, rows[1:]


def load(path, env):
    with Path(path).open(encoding="utf-8-sig") as source:
        return parse(source, env)


def check_decision(env, row, result):
    actual = decision_row(env, row["action"], result, positioned="position" in row)
    if actual != row:
        fields = sorted(key for key in row.keys() | actual.keys() if row.get(key) != actual.get(key))
        raise ValueError(f"replay diverged at turn {actual['turn']} ({', '.join(fields)})")


class ReplayTurn:
    """A web drop can end a turn before continuous physics stops."""

    def __init__(self, env, row):
        self.env = env
        self.remaining = row["ticks"]
        self.ticks = row["ticks"]
        self.frames = dict(row.get("frame_steps", ()))
        if "position" in row:
            env.begin_desktop_decision_at_position(row["action"], row["position"])
        else:
            env.begin_decision(row["action"])

    def active(self):
        return self.remaining > 0 and self.env.decision_active()

    def tick(self):
        n = self.frames.get(self.ticks - self.remaining, 1)
        self.remaining -= n
        active = self.env.tick() if n == 1 else self.env.advance_frame(n)
        return active and self.remaining > 0


class Playback:
    """Advance recorded turns independently of the live scene's drop clock."""

    def __init__(self, env, rows):
        self.env = env
        self.rows = rows
        self.rewind()

    def rewind(self):
        self.index = 0
        self._turn = None
        self.divergence = None

    def active(self):
        return self._turn is not None

    def next_row(self):
        return self.rows[self.index] if self.index < len(self.rows) else None

    def has_next(self):
        return self.divergence is None and self.index < len(self.rows)

    def begin(self):
        self._turn = ReplayTurn(self.env, self.rows[self.index])
        if not self._turn.active():
            self._complete()

    def tick(self):
        if self._turn.tick():
            return True
        self._complete()
        return False

    def _complete(self):
        self._turn = None
        try:
            check_decision(self.env, self.rows[self.index], self.env.last_result())
        except ValueError as error:
            self.divergence = str(error)
        else:
            self.index += 1


def verify(path, env):
    seed, rows = load(path, env)
    env.reset(seed=seed)
    # A positioned drop can also interrupt the preceding discrete action.
    timed = any("position" in row for row in rows)
    if timed:
        playback = Playback(env, rows)
        while playback.has_next():
            playback.begin()
            while playback.active():
                playback.tick()
        if playback.divergence:
            raise ValueError(playback.divergence)
    else:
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
