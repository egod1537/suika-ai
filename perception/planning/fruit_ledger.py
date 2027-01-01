"""Count materials for a double from public drops and scored merge events.

For scoring and replay audits only.  No change to the observation, reward or
choice of action.  Start with an empty board and keep leftovers across clears.
"""

import numpy as np

from .cycles import event_key, is_double


def current_type(ob, profile):
    """Only the currently shown fruit contributes, never the next preview."""
    shown = ob["global"][: profile.S]
    if not ((shown == 0) | (shown == 1)).all() or shown.sum() != 1:
        raise ValueError("expected one current fruit")
    return int(shown.argmax())


class FruitLedger:
    """An independent conservation check and milestones for one whole game."""

    def __init__(self, profile):
        self.p = profile
        self.goal = 1 << profile.K
        self.maximum_drop = 1 << (profile.S - 1)
        self.pieces = [0] * profile.K
        self.spawned = [0] * profile.S
        self.first = {}
        self.units = self.total = self.turn = 0
        self.seen = set()
        self.removed = []
        self.highest_companion = None

    def _mark(self, name):
        if name not in self.first:
            self.first[name] = dict(drops=self.turn, units=self.units)

    def step(self, dropped, info, board):
        """Reconcile after each native interval, including intervals with no drop."""
        if dropped is not None:
            if type(dropped) is not int or not 0 <= dropped < self.p.S:
                raise ValueError("invalid drop type")
            self.turn += 1
            self.pieces[dropped] += 1
            self.spawned[dropped] += 1
            self.total += 1 << dropped
            self.units += 1 << dropped
            if self.units >= self.goal // 2:
                self._mark("one_top_units")
            if self.units >= self.goal:
                self._mark("double_units")
        if info["turn"] != self.turn:
            raise ValueError("drop count disagreement")

        n = self.p.K
        for m in info["merge_events"]:
            key = event_key(m)
            if key in self.seen:
                continue
            self.seen.add(key)
            k = m["input_type"]
            if type(k) is not int or not 0 <= k < n or self.pieces[k] < 2:
                raise ValueError("missing merge inputs")
            self.pieces[k] -= 2
            if is_double(m, self.p):
                self.units -= self.goal
                self.removed.append(
                    dict(drops=self.turn, tick=m["tick"], carried_units=self.units)
                )
            elif k + 1 < n and m["result_type"] == k + 1:
                self.pieces[k + 1] += 1
                if k + 1 == n - 1:
                    self._mark("first_top")
                    if self.pieces[-1] >= 2:
                        self._mark("two_tops")
            else:
                raise ValueError("nonconserving merge")

        # Verify the actual board independently, not just the event totals.
        kinds = board[:, 2]
        if not ((kinds >= 0) & (kinds < n) & (kinds == np.floor(kinds))).all():
            raise ValueError("invalid observed type")
        observed = np.bincount(kinds.astype(np.int64), minlength=n)
        if observed.tolist() != self.pieces or self.units < 0:
            raise ValueError("fruit inventory drift")
        if self.pieces[-1]:
            # At the end of the interval only. A transient pair may merge earlier.
            other = next(
                (i for i in range(n - 1, -1, -1) if self.pieces[i] > int(i == n - 1)),
                None,
            )
            if other is not None:
                if self.highest_companion is None or other > self.highest_companion:
                    self.highest_companion = other
                if self.pieces[-2]:
                    self._mark("top_and_melon")

    def report(self, removals):
        if (
            len(self.removed) != removals
            or self.units + removals * self.goal != self.total
            or self.units != sum(v << k for k, v in enumerate(self.pieces))
        ):
            raise ValueError("unbalanced fruit inventory")
        deficit = max(0, self.goal - self.units)
        return dict(
            units_per_double=self.goal,
            dropped_units=self.total,
            units_left=self.units,
            missing_units=deficit,
            min_extra_drops=(deficit + self.maximum_drop - 1) // self.maximum_drop,
            drop_counts=self.spawned.copy(),
            final_counts=self.pieces.copy(),
            first=self.first.copy(),
            highest_companion=self.highest_companion,
            clears=self.removed.copy(),
        )
