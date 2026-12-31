"""A deliberately biased camera cohort from immutable stochastic training histories."""

import hashlib
import re

import numpy as np


def rare_fold(seed):
    """Assign before rendering, independently of model, score, pose, or detector."""
    return "val" if hashlib.sha256(str(seed).encode()).digest()[0] < 128 else "train"


def replay_tasks(rows, per, windows):
    """Use whole game seeds. Repeated tags for the same trajectory are not new games."""
    if (
        not isinstance(rows, list)
        or not 1 <= len(rows) <= 40
        or type(per) is not int
        or not 3 <= per <= 24
        or per * len(rows) != windows
    ):
        raise ValueError("unexpected rare camera budget")
    items = []
    used = set()
    hashes = set()
    for i, r in enumerate(rows):
        if (
            set(r) != {"seed", "split", "trajectory", "source"}
            or type(r["seed"]) is not int
            or not 0 <= r["seed"] < 2**64
            or r["split"] != rare_fold(r["seed"])
            or not re.fullmatch("[a-f0-9]{64}", r["trajectory"])
            or not re.fullmatch("[a-f0-9]{64}", r["source"])
            or r["seed"] in used
            or r["trajectory"] in hashes
        ):
            raise ValueError("invalid or overlapping training game")
        used.add(r["seed"])
        hashes.add(r["trajectory"])
        items.append(
            dict(
                episode_id=f"ep{i:07d}",
                index=i,
                seed=r["seed"],
                split=r["split"],
                windows=per,
            )
        )
    return items


def clips(plan, births, per, stride):
    """Stratify live inputs after the two highest tiers first appear, never spanning a command."""
    ends = plan.boundaries[:-1]
    if (
        not plan.terminal
        or not 3 <= per <= len(ends)
        or len(births) != 2
        or stride != 2
        or births[0] > births[1]
    ):
        raise ValueError("expected a completed game with both high tiers")
    ready = [
        t for i, t in enumerate(ends) if t - (ends[i - 1] if i else 0) > 3 * stride
    ]
    if len(ready) < per:
        raise ValueError("not enough independent decisions")
    chosen = set()

    def add(values, n):
        if not values or n <= 0:
            return
        for i in np.rint(np.linspace(0, len(values) - 1, min(len(values), n))).astype(
            int
        ):
            chosen.add(values[i])

    # Include the first eligible pose, motion after creation and settled poses.
    # Some games end at creation; count those absences in the label histogram.
    add([t for t in ready if t >= births[1]], per - per // 3)
    add([t for t in ready if births[0] <= t < births[1]], per - len(chosen))
    add([t for t in ready if t not in chosen], per - len(chosen))
    if len(chosen) != per:
        raise ValueError("incomplete replay windows")
    return [list(range(t - 3 * stride, t + 1, stride)) for t in sorted(chosen)]
