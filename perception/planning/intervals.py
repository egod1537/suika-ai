"""Public timing masks and separate actual, time-discounted and shaped reward."""

import numpy as np

from .cycles import event_key, geometry, is_double, quality, world_objects


def legal_mask(drop_mask, env, drops, successive, alive=True):
    mask = np.asarray(drop_mask, dtype=bool)
    n = env["drop_positions"]
    if mask.shape[-1] != n:
        raise ValueError("drop mask width")
    active = np.broadcast_to(np.asarray(alive, bool), mask.shape[:-1])
    out = mask & active[..., None]
    if env["hold_mode"] == "drop_wait":
        can = out.any(-1) & (np.asarray(successive) < env["max_consecutive_waits"])
        if env["arm_after_drop"]:
            can = can & (np.asarray(drops) > 0)
        out = np.concatenate(
            [
                out,
                np.broadcast_to(
                    can[..., None], (*mask.shape[:-1], len(env["wait_ticks"]))
                ),
            ],
            axis=-1,
        )
    if np.any(active & ~out.any(-1)):
        raise ValueError("no action in live state")
    return out


def dispatch(actions, mask, env):
    ids = np.asarray(actions)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(mask) != len(ids)
        or (ids < 0).any()
        or (ids >= mask.shape[-1]).any()
        or not mask[np.arange(len(ids)), ids].all()
    ):
        raise ValueError("illegal command before execution")
    return [
        (int(a), None)
        if a < env["drop_positions"]
        else (None, env["wait_ticks"][int(a) - env["drop_positions"]])
        for a in ids
    ]


def components(info, actual, p, study, *, before=None, after=None, terminal=False):
    settings = study["ppo"]
    timed = settings["discount"] == "time"
    delta = info["physics_ticks"]
    unit = settings["reference_ticks"] if timed else None
    if delta <= 0 or (timed and not unit):
        raise ValueError("bad duration")
    length = delta / unit if timed else 1.0
    gamma = settings["gamma"]
    start = info["total_physics_ticks"] - delta
    shape = study["reward"]
    bonus = score = base = removals = 0
    seen = set()
    for m in info["merge_events"]:
        key = event_key(m)
        if key in seen:
            continue
        seen.add(key)
        ticks = m["tick"] - start
        if not 0 < ticks <= delta:
            raise ValueError("merge outside action")
        discount = (gamma ** (ticks / unit)) if timed else 1.0
        score += m["points"]
        base += m["points"] * discount
        if is_double(m, p):
            bonus += shape["double_bonus"] * discount
            removals += 1
    if actual != score:
        raise ValueError("score delta outside event stream")
    residual = 0.0
    if shape["residual_weight"]:

        def potential(ob):
            g = geometry(world_objects(ob, p), p, study["env"])
            return quality(g, p, study["env"], shape["potential"])

        # The initial potential is also subtracted. No occupancy bonus is paid per wait.
        residual = shape["residual_weight"] * (
            (0.0 if terminal else gamma**length * potential(after)) - potential(before)
        )
    return dict(
        raw_score=actual,
        discounted_score=base,
        bonus=bonus,
        potential=residual,
        reward=base + bonus + residual,
        removals=removals,
        duration=length,
    )


def delayed_labels(raw, horizon):
    """At step t include transition t. Horizon in drops. Unknown tails have zero loss."""
    if horizon < 1:
        raise ValueError("horizon")
    steps, n = raw["terminated"].shape
    if not np.all(raw["policy_version"] == raw["policy_version"][0, 0]):
        raise ValueError("mixed label policies")
    y = np.zeros((steps, n, 2), np.float32)
    valid = np.zeros((steps, n, 2), bool)
    drops = np.zeros(n, np.int32)
    lost = np.zeros(n, bool)
    cycle = np.full(n, -1, np.int8)
    for t in range(steps - 1, -1, -1):
        terminal = raw["terminated"][t]
        cut = raw["truncated"][t] | ~raw["valid"][t]
        if t + 1 < steps:
            cut = cut | (raw["episode_id"][t] != raw["episode_id"][t + 1])
        drops[terminal | cut] = 0
        lost[cut] = False
        lost[terminal] = True
        cycle[cut] = -1
        cycle[terminal] = 0
        cycle[raw["removals"][t] > 0] = 1
        drops += (raw["is_drop"][t] & ~terminal).astype(np.int32)
        y[t, :, 0] = cycle == 1
        valid[t, :, 0] = (cycle != -1) & raw["valid"][t]
        # A gameover on exactly the H-th drop is a failure to survive H drops.
        y[t, :, 1] = drops >= horizon
        valid[t, :, 1] = ((drops >= horizon) | lost) & raw["valid"][t]
        if cut.any() and not raw["valid"][t].all():
            bad = ~raw["valid"][t]
            drops[bad] = 0
            lost[bad] = False
            cycle[bad] = -1
    return y, valid
