"""Exercise the headless simulator with seeded actions and physics invariants."""

import argparse
import itertools
import json
import math
import random
from pathlib import Path

from . import Simulator


def smoke(steps, config=None, seed=42):
    env = Simulator(config)
    rng = random.Random(seed)
    env.reset(seed)
    bins = env.schema()["actions"]
    episodes = timeouts = merges = 0
    max_relative_overlap = 0.0
    deep_overlap_samples = 0
    previous_deep = set()
    for step in range(steps):
        obs, _, terminated, truncated, info = env.step(rng.randrange(bins))
        if info["error"]:
            raise RuntimeError(f"step {step}: {info['termination_reason']}")
        if not all(math.isfinite(value) for value in obs["objects"][obs["object_mask"]].flat):
            raise RuntimeError(f"step {step}: non-finite observation")
        consumed = set()
        for event in info["merge_events"]:
            first, second = event["first"], event["second"]
            if first == second or first in consumed or second in consumed:
                raise RuntimeError(f"step {step}: duplicate merge input")
            consumed.update((first, second))
        state = env.render_state()
        bodies = state["objects"]
        radii = state["radii"]
        ids = [body["id"] for body in bodies]
        if ids != sorted(set(ids)) or consumed.intersection(ids):
            raise RuntimeError(f"step {step}: invalid entity references")
        deep = set()
        for first, second in itertools.combinations(bodies, 2):
            limit = radii[first["type"]] + radii[second["type"]]
            distance = math.hypot(first["x"] - second["x"], first["y"] - second["y"])
            overlap = max(0.0, 1 - distance / limit)
            max_relative_overlap = max(max_relative_overlap, overlap)
            if overlap > 0.30:
                pair = (first["id"], second["id"])
                deep.add(pair)
                if pair in previous_deep:
                    raise RuntimeError(f"step {step}: tokens {pair} still overlap by {overlap:.1%}")
        deep_overlap_samples += len(deep)
        previous_deep = deep
        timeouts += info["decision_timeout"]
        merges += info["merge_count"]
        if terminated or truncated:
            episodes += 1
            env.reset((seed + episodes) % 2**64)
            previous_deep.clear()
    return {
        "steps": steps,
        "episodes": episodes,
        "timeouts": timeouts,
        "merges": merges,
        "max_relative_overlap": max_relative_overlap,
        "isolated_deep_overlap_samples": deep_overlap_samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    print(json.dumps(smoke(args.steps, args.config, args.seed), allow_nan=False))


if __name__ == "__main__":
    main()
