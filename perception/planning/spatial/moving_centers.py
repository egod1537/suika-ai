"""A public kinematic proposal, audited separately from the fixed search arms.

Each variant pays for at most one new bin by removing the last non-anchor
proposal. A projection never uses a future contact time, a subsequent frame,
the actual NEXT continuation, an entity ID or an angle.
"""

import numpy as np

from .motion_key import MIN_SPEED, objects

LAGS = (4, 8)


def target(ob, p):
    """Highest moving match. Only horizontal movement can change x."""
    current = ob["global"][: p.S]
    if current.sum() != 1:
        raise ValueError("no visible current fruit")
    kind = int(current.argmax())
    matches = [q for q in objects(ob, p) if q[0] == kind and abs(q[3]) >= MIN_SPEED]
    return min(matches, key=lambda q: (-q[2], q[1], q[3], q[4]), default=None)


def center(t, xs, hz, lag):
    if hz <= 0 or lag not in (0, *LAGS) or t is None:
        raise ValueError("invalid public projection")
    return int(np.abs(xs - (t[1] + t[3] * lag / hz)).argmin())


def choices(ob, p, xs, width):
    """Use an unshuffled version of the original proposal priority."""
    if width not in (12, 16) or len(xs) < width or not np.all(np.diff(xs) > 0):
        raise ValueError("invalid proposal budget")
    grid = np.arange(len(xs))
    original = np.linspace(0, len(xs) - 1, width // 2).round().astype(int).tolist()
    moving = target(ob, p)
    k = int(ob["global"][: p.S].argmax())
    r = p.radii[k]
    for _, x in sorted((-y, x) for j, x, y, _, _ in objects(ob, p) if j == k):
        for aim in (x, x - r, x + r):
            a = int(np.abs(xs - aim).argmin())
            if a not in original and len(original) < width:
                original.append(a)
    while len(original) < width:
        original.append(int(np.abs(grid[:, None] - grid[original]).min(1).argmax()))
    result = dict(base=original)
    for lag in LAGS:
        chosen = original.copy()
        if moving:
            extra = center(moving, xs, p.hz, lag)
            if extra not in original:
                protected = set(original[: width // 2]) | {center(moving, xs, p.hz, 0)}
                i = max(i for i, b in enumerate(original) if b not in protected)
                chosen[i] = extra
        result[str(lag)] = chosen
    if any(
        len(set(a)) != width or len(set(a) - set(original)) > 1 for a in result.values()
    ):
        raise ValueError("different budget")
    return result
