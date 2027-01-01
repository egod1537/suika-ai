import time

import numpy as np

from .state import InvalidPhysics, candidates, same, seed_for, step


def baseline(env, ob, p, method, seed, width=8):
    if method == "random":
        return int(
            np.random.default_rng(seed).choice(np.flatnonzero(ob["action_mask"]))
        ), {}
    actions = candidates(env, ob, p, width)
    if method == "heuristic":
        return actions[0], {}
    if method not in ("greedy", "mc2"):
        raise ValueError("unknown agent")
    start = time.perf_counter()
    original = env.state_hash()
    snap = env.snapshot("fast")
    copy = env.clone("fast")
    ticks = 0
    best = -float("inf")
    choice = None
    invalid = 0
    restore = 0
    for a in actions:
        t = time.perf_counter()
        copy.restore(snap)
        restore += time.perf_counter() - t
        copy.reseed_future(seed_for("baseline", seed, 0))
        try:
            o, r, term, trunc, info = step(copy, a)
            ticks += info["physics_ticks"]
            if method == "mc2" and not term and not trunc:
                second = candidates(copy, o, p, 1)[0]
                copy.reseed_future(seed_for("baseline", seed, 1))
                _, r2, _, _, info = step(copy, second)
                r += r2
                ticks += info["physics_ticks"]
        except InvalidPhysics:
            invalid += 1
            continue
        if r > best:
            best, choice = r, a
    if original != env.state_hash() or not same(ob, env.observe()):
        raise AssertionError("root mutated")
    if choice is None:
        raise InvalidPhysics("no accepted rollout")
    return choice, dict(
        completed=len(actions) - invalid,
        nodes=len(actions),
        ticks=ticks,
        invalid=invalid,
        restore_ms=restore * 1000,
        latency_ms=(time.perf_counter() - start) * 1000,
    )
