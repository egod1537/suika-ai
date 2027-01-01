"""Exact Classic score accounting, independent of physics and future tokens.

Let p(k) denote the points scored by merging two fruits of type k.
Assign the stock at that tier a bookkeeping weight v(k) such that
2 v(k) = p(k) + v(k+1), where v(11)=0 because two watermelons disappear.
Weights are integers in units of 1/2048 point. They are neither expected
returns nor estimates of whether any two objects can reach one another.
"""

from collections import defaultdict
from itertools import zip_longest

from .stages import GOAL, LIMITS, StageLedger

SCORES = (1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66)
KINDS = len(SCORES)
SPAWN = 5
ANCESTRY = ("older_drop", "older_tick", "newer_drop", "newer_tick", "birth_tick")


def credits():
    v = 0
    out = []
    for points in reversed(SCORES):
        v, r = divmod(points * GOAL + v, 2)
        if r:
            raise ValueError("inexact unit")
        out.append(v)
    return tuple(reversed(out))


VALUE = credits()


def amount(counts):
    if len(counts) not in (SPAWN, KINDS) or any(
        type(n) is not int or n < 0 for n in counts
    ):
        raise ValueError("invalid fruit counts")
    return sum(n * VALUE[k] for k, n in enumerate(counts))


def needed(counts, target=10):
    """Fewest merges to create one target with no new drops, ignoring positions.

    Each chosen leaf has power-of-two mass. Starting with the largest size
    no bigger than the target, the remaining requirement is always a multiple
    of the next size. Substituting two smaller leaves cannot lower the count.
    A tree with m such leaves needs exactly m-1 merges. Larger items cannot
    split. A new drop or a constraint on contact can change the answer.
    """
    amount(counts)
    if type(target) is not int or not 0 <= target < len(counts):
        raise ValueError("unknown target")
    left, leaves = 1 << target, 0
    for k in range(target, -1, -1):
        n = min(counts[k], left >> k)
        leaves += n
        left -= n << k
    return None if left else leaves - 1


def by_kind(incoming, final):
    """Independently reconstruct every merge count from the two inventories."""
    if len(incoming) != SPAWN or len(final) != KINDS:
        raise ValueError("wrong inventory dimensions")
    amount(incoming)
    amount(final)
    carried = 0
    merges = []
    for before, after in zip_longest(incoming, final, fillvalue=0):
        carried, r = divmod(carried + before - after, 2)
        if r or carried < 0:
            raise ValueError("unbalanced fruit inventory")
        merges.append(carried)
    return merges


def check(incoming, final, *, score, clears, merges, mass):
    counts = by_kind(incoming, final)
    if (
        sum(n << i for i, n in enumerate(incoming)) != mass
        or sum(counts) != merges
        or counts[-1] != clears
        or sum(n * p for n, p in zip(counts, SCORES, strict=True)) != score
        or amount(incoming) - amount(final) != GOAL * score
    ):
        raise ValueError("inventory, score or clear count disagrees")
    return counts


def first_watermelon(events):
    """Follow the two actual parents, since unrelated melons can coexist."""
    melons = {}
    for m in events:
        if m["kind"] == 9:
            if m["child"] is None or m["child"] in melons:
                raise ValueError("invalid melon ID")
            melons[m["child"]] = m
        elif m["kind"] == 10 and not m["clear"]:
            a, b = m["first"], m["second"]
            if (
                a == b
                or a not in melons
                or b not in melons
                or m["parents"] != [melons[a]["id"], melons[b]["id"]]
            ):
                raise ValueError("invalid watermelon ancestry")
            older, newer = sorted(
                (melons[i]["drop"], melons[i]["tick"]) for i in (a, b)
            )
            if not 0 < older[1] <= newer[1] <= m["tick"] or newer[0] > m["drop"]:
                raise ValueError("invalid melon chronology")
            return dict(zip(ANCESTRY, (*older, *newer, m["tick"]), strict=True))
    return dict.fromkeys(ANCESTRY)


def inspect(replay, live_through):
    """Recompute the ledger for each drop including the physical terminal."""
    tokens, scores = replay["tokens"], replay["scores"]
    if not tokens or live_through not in (len(tokens) - 1, len(tokens)):
        raise ValueError("invalid observation boundary")
    by_turn = defaultdict(list)
    for event in replay["merges"]:
        k = event["kind"]
        t = event["drop"]
        gone = event["clear"]
        if (
            not 1 <= t <= len(tokens)
            or not 1 <= k < KINDS
            or gone != (event["child"] is None)
            or gone
            and k != KINDS - 1
        ):
            raise ValueError("invalid archived event")
        by_turn[t].append(
            event
            | {
                "input_type": KINDS - 1 if gone else k - 1,
                "result_type": None if gone else k,
                "result_id": event["child"],
            }
        )
    book = StageLedger()
    first = best = best_turn = first_pair = None
    n_pair = 0
    incoming = [0] * SPAWN
    for turn, (k, score) in enumerate(zip(tokens, scores, strict=True), 1):
        entered = book.step(k, by_turn[turn], live=turn <= live_through)
        incoming[k] += 1
        if (
            score != book.points
            or amount(incoming) - amount(book.counts) != GOAL * score
        ):
            raise ValueError("score changed within replay")
        if "eligible/W" in entered:
            if first is not None or not LIMITS["W"] <= book.total < LIMITS["W"] + 16:
                raise ValueError("missed first live crossing")
            first = book.counts.copy()
        if turn <= live_through and first is not None and not book.clears:
            cost = needed(book.counts)
            if best is None or cost < needed(best):
                best = book.counts.copy()
                best_turn = turn
            if cost == 1 and not book.births:
                if first_pair is None:
                    first_pair = turn
                n_pair += 1
    return (
        incoming,
        book,
        {
            **first_watermelon(replay["merges"]),
            "crossing": first,
            "closest": best,
            "closest_drop": best_turn,
            "pair_drop": first_pair,
            "pair_frames": n_pair,
        },
    )
