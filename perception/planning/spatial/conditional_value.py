"""Second decisions may condition on the third kind only after observing it.

The input table has one row per legal NEXT position and one column per
possible third fruit. A single current move is selected after averaging.
There is no physical third drop, future seed input or extra network call.
"""

import numpy as np

from .batch import extract
from .next_search import CHILDREN, PRIOR, select


def tail_table(boards, p, danger, cfg):
    """Reuse each physical leaf for every kind. Discard the realized queue."""
    if not boards or p.S != 5:
        raise ValueError("expected five possible public fruit")
    batch = {
        k: np.repeat(np.stack([b[k] for b in boards]), p.S, axis=0)
        for k in ("objects", "object_mask", "global")
    }
    g = batch["global"]
    g[:, : 2 * p.S] = 0
    g[:, : p.S] = np.tile(np.eye(p.S), (len(boards), 1))
    result, _ = extract(batch, p, danger, cfg)
    return (result @ np.asarray(cfg.weights)).reshape(len(boards), p.S)


def order(values, alive, probabilities):
    values = np.asarray(values, float)
    alive = np.asarray(alive)
    chance = np.asarray(probabilities, float)
    if (
        values.ndim != 2
        or values.shape[0] < 1
        or alive.shape != (values.shape[0],)
        or alive.dtype != bool
        or chance.shape != (values.shape[1],)
        or not np.isfinite(values).all()
        or not np.isfinite(chance).all()
        or np.any(chance < 0)
        or not np.isclose(chance.sum(), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("invalid offer table")
    legal = alive if alive.any() else np.ones(len(alive), bool)
    fixed_value = values @ chance
    fixed = int(np.argmax(np.where(legal, fixed_value, -np.inf)))
    replies = np.argmax(np.where(legal[:, None], values, -np.inf), axis=0)
    gain = values[replies, np.arange(len(chance))] - values[fixed]
    # Preserve the fixed reply on all equal-value columns.
    replies[gain <= 1e-12] = fixed
    gain[gain <= 1e-12] = 0
    return dict(
        fixed=fixed,
        actions=replies.tolist(),
        value=float(fixed_value[fixed]),
        premium=float(gain @ chance),
        probability=float(chance[replies != fixed].sum()),
    )


def revalue(first, by_kind, probabilities):
    """Averaging each reply first must reconstruct the already recorded decision."""
    replies = first["replies"]
    if (
        len(replies) != CHILDREN
        or len({r["action"] for r in replies}) != CHILDREN
        or not np.allclose(
            np.asarray(by_kind) @ np.asarray(probabilities),
            [q["value"] for q in replies],
            atol=1e-8,
            rtol=0,
        )
    ):
        raise ValueError("cannot reproduce baseline")
    alive = [not q["terminal"] for q in replies]
    r = order(by_kind, alive, probabilities)
    pos = r["fixed"]
    before = PRIOR * first["first"] + (1 - PRIOR) * r["value"]
    # Numerical roundoff can select another member of an exact tied set.
    actual = next(i for i, q in enumerate(replies) if q["action"] == first["second"])
    if (
        abs(first["value"] - before) > 1e-8
        or alive[pos] != alive[actual]
        or abs(replies[pos]["value"] - replies[actual]["value"]) > 1e-10
    ):
        raise ValueError("different unconditional winner")
    return dict(
        action=first["action"],
        second=first["second"],
        replies_by_kind=[replies[j]["action"] for j in r["actions"]],
        live_replies=sum(alive),
        old=first["value"],
        value=first["value"] + (1 - PRIOR) * r["premium"],
        premium=(1 - PRIOR) * r["premium"],
        conditional_probability=r["probability"],
    )


def decide(first, updated, old):
    """Candidates are in original first-rank order. Keep that order on ties."""
    if (
        len(first) != len(updated)
        or not first
        or [q["action"] for q in first] != [q["action"] for q in updated]
        or select(first)["action"] != old
        or any(
            a["live_replies"] != b["live_replies"]
            for a, b in zip(first, updated, strict=True)
        )
    ):
        raise ValueError("different beam")
    winner = select(updated)
    if winner["value"] + 1e-10 < select(first)["value"]:
        raise ValueError("negative value of information")
    return winner
