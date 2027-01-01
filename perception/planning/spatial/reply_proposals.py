"""Development comparison at depth two. Only the public NEXT is used.

The six equally spaced anchors are fixed in both arms. The interval arm
allocates at most four other positions before filling from the original list.
This variant is separate from the frozen 16+4x12 experiment.
"""

import numpy as np

from planning.state import seed_for

from .interval_proposals import intervals, public_inputs, surface
from .next_search import CHILDREN, proposals


def variants(legal, xs, current, objects, radii):
    if (
        CHILDREN != 12
        or len(legal) != 512
        or not np.array_equal(legal, np.arange(512))
        or len(xs) != 512
    ):
        raise ValueError("expected a full Classic grid")
    anchors = np.linspace(0, len(legal) - 1, 6).round().astype(int).tolist()
    original = anchors.copy()
    radius = radii[current]
    for _, x in sorted((-y, x) for x, y, k in objects if k == current):
        for target in (x, x - radius, x + radius):
            i = int(np.abs(xs - target).argmin())
            if i not in original and len(original) < CHILDREN:
                original.append(i)
    while len(original) < CHILDREN:
        original.append(
            int(np.abs(legal[:, None] - legal[original]).min(axis=1).argmax())
        )
    idx, kind = surface(xs, current, radii, objects)
    missing = []
    for i, j in intervals(legal, idx):
        if not any(i <= a < j for a in anchors):
            priority = 0 if kind[i] == current else 1 if kind[i] == current + 1 else 2
            missing.append((priority, j - i, (i + j - 1) // 2))
    supplement = [x for _, _, x in sorted(missing)[:4]]
    middle = [(a + b) // 2 for a, b in zip(anchors, anchors[1:])]

    def keep(extra):
        return list(dict.fromkeys(anchors + extra + original))[:CHILDREN]

    return dict(
        orig=original,
        interval=keep(supplement),
        gaps=keep(middle),
        even=np.linspace(0, len(legal) - 1, CHILDREN).round().astype(int).tolist(),
    )


def reply_sets(env, obs, p, tie):
    legal, xs, k, objects = public_inputs(env, obs, p)
    choices = variants(legal, xs, k, objects, p.radii)
    expected = proposals(env, obs, p, CHILDREN, tie)
    for bins in choices.values():
        if len(set(bins)) != CHILDREN:
            raise ValueError("different NEXT budget")
        np.random.default_rng(seed_for("spatial-tie", tie)).shuffle(bins)
    if choices["orig"] != expected:
        raise ValueError("NEXT proposal drift")
    return choices


def status(outcomes, legal):
    """An empty beam is not proof that all legal replies end the game."""
    keys = set(outcomes)
    if not keys or not keys <= set(legal) or len(keys) != len(outcomes):
        raise ValueError("invalid reply set")
    if any(q["cut"] for q in outcomes.values()):
        raise ValueError("censored reply")
    live = [r for r in outcomes.values() if not r["terminal"]]
    return dict(
        tried=len(keys),
        live=len(live),
        best=max((r["raw"] for r in live), default=None),
        outcome="live"
        if live
        else "all_legal_terminal"
        if len(keys) == len(set(legal))
        else "no_live_sample",
    )


def segments(outcomes):
    if set(outcomes) != set(range(512)):
        raise ValueError("incomplete enumeration")
    out = []
    for i in range(512):
        row = outcomes[i]
        if row["cut"]:
            raise ValueError("censored reply")
        if row["terminal"]:
            continue
        score = row["raw"]
        if out and out[-1]["through"] + 1 == i and out[-1]["gain"] == score:
            out[-1]["through"] = i
        else:
            out.append(dict(start=i, through=i, gain=score))
    return out
