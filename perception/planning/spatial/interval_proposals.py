"""Use up to four of sixteen proposals for unrepresented first-contact intervals.

Selection sees only the public center and radius of each disk. Per-fruit
identity here means a row of the current observation, never a simulator ID.
This static vertical ray does not identify actual contact on a moving board.
"""

import numpy as np

from planning.state import seed_for

from .next_search import WIDTH, proposals

RESERVE = 4


def surface(xs, current, radii, objects):
    """For every grid position return the index and kind of the highest hit disk."""
    xs = np.asarray(xs, dtype=float)
    if xs.ndim != 1 or not xs.size or not np.isfinite(xs).all():
        raise ValueError("invalid horizontal grid")
    r = radii[current]
    if not len(objects):
        empty = np.full(len(xs), -1, dtype=int)
        return empty, empty.copy()
    x, y, k = np.asarray(objects, dtype=float).T
    k = k.astype(int)
    rr = np.asarray(radii)[k] + r
    vertical = rr[:, None] ** 2 - (xs - x[:, None]) ** 2
    h = np.where(vertical >= 0, y[:, None] + np.sqrt(vertical.clip(0)), -np.inf)
    idx = h.argmax(axis=0)
    idx[h.max(0) < r] = -1
    return idx, np.where(idx >= 0, k[idx], -1)


def intervals(legal, idx):
    """Partition by contiguous legal bins AND hit object, allowing repeated objects."""
    bounds = np.r_[
        0, np.flatnonzero((np.diff(idx) != 0) | (np.diff(legal) != 1)) + 1, len(legal)
    ]
    return [(int(a), int(b)) for a, b in zip(bounds, bounds[1:]) if idx[a] >= 0]


def coverage(legal, idx, kinds, current, actions):
    mask = np.isin(legal, actions)
    if mask.sum() != len(actions):
        raise ValueError("duplicate or illegal proposals")
    parts = intervals(legal, idx)
    same = kinds == current
    higher = kinds == current + 1
    missed = sum(not mask[a:b].any() for a, b in parts)
    return dict(
        roots=1,
        available=int(same.any()),
        intervals=len(parts),
        missed=missed,
        missed_any=int(missed > 0),
        miss_same=int(same.any() and not (mask & same).any()),
        higher_when_absent=int(not same.any() and higher.any()),
        miss_higher_when_absent=int(
            not same.any() and higher.any() and not (mask & higher).any()
        ),
    )


def complete(legal, xs, objects, current, radii, rays, reserve):
    """Keep the anchors. Spend remaining slots on matching shoulders and large gaps."""
    width = min(WIDTH, len(legal))
    if not width or not 0 <= reserve <= RESERVE:
        raise ValueError("invalid proposal budget")
    chosen = (
        np.linspace(0, len(legal) - 1, max(1, width // 2)).round().astype(int).tolist()
    )
    idx, kinds = rays
    pool = []
    for a, b in intervals(legal, idx):
        if not any(a <= i < b for i in chosen):
            level = 0 if kinds[a] == current else 1 if kinds[a] == current + 1 else 2
            pool.append((level, b - a, (a + b - 1) // 2))
    added = [i for _, _, i in sorted(pool)[: min(reserve, width - len(chosen))]]
    chosen.extend(added)
    matches = sorted((-y, x) for x, y, k in objects if k == current)
    r = radii[current]
    for _, x in matches:
        for pos in (x, x - r, x + r):
            a = int(np.abs(xs - pos).argmin())
            if a not in chosen and len(chosen) < width:
                chosen.append(a)
    while len(chosen) < width:
        gaps = np.abs(legal[:, None] - legal[chosen]).min(1)
        chosen.append(int(gaps.argmax()))
    return legal[chosen].tolist(), len(added)


def public_inputs(env, ob, p):
    legal = np.flatnonzero(ob["action_mask"])
    grid = np.linspace(
        env.action_position(0), env.action_position(p.actions - 1), p.actions
    )[legal]
    current = int(ob["global"][: p.S].argmax())
    objects = [
        (float(r[0]) * p.width, float(r[1]) * p.height, int(r[4:].argmax()))
        for r in ob["objects"][ob["object_mask"]]
    ]
    return legal, grid, current, objects


def reserve_proposals(env, ob, p, tie, *, reserve=RESERVE):
    if not reserve:
        return proposals(env, ob, p, WIDTH, tie)
    legal, xs, current, objects = public_inputs(env, ob, p)
    rays = surface(xs, current, p.radii, objects)
    chosen, _ = complete(legal, xs, objects, current, p.radii, rays, reserve)
    np.random.default_rng(seed_for("spatial-tie", tie)).shuffle(chosen)
    return chosen
