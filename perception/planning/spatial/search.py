"""Search-only adapters. Sample future previews independently of the live world."""

import time

import numpy as np

from planning.intervals import legal_mask
from planning.search import Options, choose, search
from planning.state import same, seed_for

from .batch import extract
from .config import StrategyConfig
from .futures import step

SCALE = 48.0
DEFAULT = StrategyConfig()
FIXED = dict(drop_positions=512, hold_mode="fixed_drop", fixed_hold_ticks=16)


def candidates(ob, env, drops=0, successive=0, width=64):
    mask = legal_mask(ob["action_mask"], env, drops, successive)
    n = env["drop_positions"]
    valid = np.flatnonzero(mask[:n])
    take = np.linspace(0, len(valid) - 1, min(width, len(valid))).round().astype(int)
    return valid[take].tolist() + (n + np.flatnonzero(mask[n:])).tolist()


def potential(ob, p, danger, cfg):
    return float(extract(ob, p, danger, cfg)[0] @ np.asarray(cfg.weights))


def greedy(world, p, plan_seed, *, cfg=DEFAULT, env=FIXED, drops=0, successive=0):
    from merge_sim import Simulator

    from experiment_runtime.studies import CLASSIC

    t0 = time.perf_counter()
    if not world.can_drop() or world.is_finished():
        raise ValueError("not a live decision")
    ob = world.observe()
    before = world.state_hash()
    danger = world.frame_state()["danger_line"]
    options = candidates(ob, env, drops, successive)
    # Tie order independent of the hidden game seed and identical for G0 and G1.
    rng = np.random.default_rng(seed_for("spatial-tie", plan_seed))
    rng.shuffle(options)
    snapshot = world.snapshot("exact")
    branch = Simulator(CLASSIC)
    restore = physics = 0.0
    ticks = 0
    leaves = []
    raw = []
    terminal = []
    room = []
    for a in options:
        t = time.perf_counter()
        branch.restore(snapshot)
        branch.reseed_future(seed_for("spatial-chance", plan_seed))
        restore += time.perf_counter() - t
        t = time.perf_counter()
        n = env["drop_positions"]
        if a < n:
            args = dict(
                drop_bin=a,
                hold_ticks=env["fixed_hold_ticks"]
                if env["hold_mode"] == "fixed_drop"
                else 0,
            )
        else:
            args = dict(wait_ticks=env["wait_ticks"][a - n])
        result, r, term, _, info = branch.step_classic_interval(**args)
        if info["error"]:
            raise RuntimeError(info["termination_reason"])
        physics += time.perf_counter() - t
        ticks += info["physics_ticks"]
        leaves.append(result)
        terminal.append(term)
        raw.append(float(r))
        rows = result["objects"][result["object_mask"]]
        top = (rows[:, 1] * p.height + np.asarray(p.radii)[rows[:, 4:].argmax(1)]).max(
            initial=0
        )
        room.append(bool(not term and top <= danger))
    if not same(ob, world.observe()) or world.state_hash() != before:
        raise AssertionError("search modified root")
    t = time.perf_counter()
    start = potential(ob, p, danger, cfg)
    batch = {
        k: np.stack([leaf[k] for leaf in leaves])
        for k in ("objects", "object_mask", "global")
    }
    values = extract(batch, p, danger, cfg)[0] @ np.asarray(cfg.weights)
    tail = np.where(terminal, 0.0, values)
    gain = np.asarray(raw) / SCALE
    rank = gain + cfg.potential_scale * (tail - start)
    return dict(
        g0=options[int(gain.argmax())],
        g1=options[int(rank.argmax())],
        options=options,
        raw=raw,
        terminal=list(map(bool, terminal)),
        viable=float(np.mean(room)),
        e=tail.tolist(),
        root=start,
        ticks=ticks,
        simulations=len(options),
        calls=len(options),
        restore_s=restore,
        physics_s=physics,
        nodes=1 + len(options),
        clones=1,
        eval_s=time.perf_counter() - t,
        elapsed_s=time.perf_counter() - t0,
    )


def mcts(world, p, plan_seed, enabled, *, cfg=DEFAULT, simulations=64, horizon=3):
    stats = dict(calls=0, eval_s=0.0)
    danger = world.frame_state()["danger_line"]
    opt = Options(
        simulations=simulations,
        horizon=horizon,
        rollout=horizon - 1,
        width=8,
        c=12.0 / SCALE,
        heuristic=enabled,
        mode="exact",
        common_random=True,
    )

    def move(branch, action):
        stats["calls"] += 1
        ob, r, term, trunc, info = step(branch, action)
        return ob, r / SCALE, term, trunc, info

    def tail(ob, p):
        t = time.perf_counter()
        y = cfg.potential_scale * potential(ob, p, danger, cfg)
        stats["eval_s"] += time.perf_counter() - t
        return y

    result = search(
        world,
        p,
        opt,
        plan_seed,
        transition=move,
        estimate=tail,
        discount=0.995,
        bootstrap_truncation=True,
    )
    if result["invalid"] or not result["completed"]:
        raise ValueError("invalid or incomplete search")
    return choose(result), dict(
        **stats,
        clones=1,
        ticks=result["ticks"],
        simulations=result["completed"],
        nodes=result["nodes"],
        restore_s=result["restore_ms"] / 1000,
        physics_s=result["steps_ms"] / 1000,
        elapsed_s=result["latency_ms"] / 1000,
    )
