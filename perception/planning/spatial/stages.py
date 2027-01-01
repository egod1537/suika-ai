"""First-cycle material and live-board milestones. Retrospective labels only.

Inputs are the fruit actually dropped and scored merge events. No observation,
reward or policy path calls this module. The mass before the first removal is
identical for all surviving actions on a shared token prefix.
"""

from collections import Counter, defaultdict
from math import hypot, sqrt
from statistics import median

TARGETS = {
    "W": (10,),
    "WM": (10, 9),
    "WMP": (10, 9, 8),
    "WMPPeach": (10, 9, 8, 7),
    "WMPPeachPear": (10, 9, 8, 7, 6),
    "WW": (10, 10),
}
LIMITS = {key: sum(1 << k for k in shape) for key, shape in TARGETS.items()}
REQUIRED = {key: Counter(shape) for key, shape in TARGETS.items()}
WINDOWS = (16, 32, 64)
GOAL = LIMITS["WW"]
ORDER = (*list(TARGETS)[:-1], "clear")


def wall_separation(width, r1, r2):
    """Lower bound on |dy| for nonintersecting rigid disks between two walls."""
    if min(width, r1, r2) <= 0 or max(r1, r2) * 2 > width:
        raise ValueError("disks do not fit")
    return sqrt(max(0.0, (r1 + r2) ** 2 - (width - r1 - r2) ** 2))


def wm_geometry(objects, profile):
    """Report actual coordinates and clearance to the rigid bound. No side preference."""
    total = profile.radii[9] + profile.radii[10]
    bound = wall_separation(profile.width, *profile.radii[9:11])
    pairs = []
    for w in (o for o in objects if o["type"] == 10):
        for m in (o for o in objects if o["type"] == 9):
            dx, dy = m["x"] - w["x"], m["y"] - w["y"]
            pairs.append(
                dict(
                    dx=dx,
                    dy=dy,
                    wall_bound=bound,
                    vertical_slack=abs(dy) - bound,
                    surface_gap=hypot(dx, dy) - total,
                    melon_higher=dy > 0,
                    watermelon_left=dx > 0,
                )
            )
    if not pairs:
        raise ValueError("no simultaneous watermelon and melon")
    return min(pairs, key=lambda x: x["surface_gap"])


class StageLedger:
    """A full episode from an empty Classic board, one call per completed drop."""

    def __init__(self):
        self.counts = [0] * 11
        self.turn = self.total = self.points = self.live_through = 0
        self.live_mass = self.first_cycle_mass = 0
        self.births, self.clears = [], []
        self.two_top_event = None
        self.ready, self.eligible, self.held = {}, {}, {}
        self.seen = set()

    def step(self, token, events, *, live, observed=None):
        """Events use the native merge schema and include any associated waits."""
        if (
            type(token) is not int
            or not 0 <= token < 5
            or self.turn != self.live_through
        ):
            raise ValueError("invalid token or action after last decision")
        self.turn += 1
        self.total += 1 << token
        self.counts[token] += 1
        if not self.clears:
            self.first_cycle_mass = self.total
            for k, mass in LIMITS.items():
                if self.total >= mass:
                    self.ready.setdefault(k, self.turn)
        for event in events:
            left, right = event["first"], event["second"]
            key = (event["tick"], min(left, right), max(left, right))
            if key in self.seen or left == right:
                raise ValueError("duplicate or self merge")
            self.seen.add(key)
            k = event["input_type"]
            if type(k) is not int or not 0 <= k <= 10 or self.counts[k] < 2:
                raise ValueError("missing input pair")
            self.counts[k] -= 2
            if event["points"] != (k + 1) * (k + 2) // 2:
                raise ValueError("unexpected Classic score")
            self.points += event["points"]
            if k == 10:
                if event["result_type"] is not None or event["result_id"] is not None:
                    raise ValueError("invalid highest pair")
                self.clears.append(self.turn)
            else:
                if event["result_type"] != k + 1 or event["result_id"] is None:
                    raise ValueError("invalid merge output")
                self.counts[k + 1] += 1
                if k == 9:
                    self.births.append(self.turn)
                    if self.counts[10] >= 2 and self.two_top_event is None:
                        self.two_top_event = self.turn
        if (
            sum(n << i for i, n in enumerate(self.counts)) + GOAL * len(self.clears)
            != self.total
        ):
            raise ValueError("nonconserving episode")
        if observed is not None and list(observed) != self.counts:
            raise ValueError("board and ledger inventory disagree")
        entered = []
        if live:
            self.live_through = self.turn
            if not self.clears:
                self.live_mass = self.total
                for k in self.ready:
                    if k not in self.eligible:
                        self.eligible[k] = self.turn
                        entered.append("eligible/" + k)
                    if k not in self.held and all(
                        self.counts[i] >= n for i, n in REQUIRED[k].items()
                    ):
                        self.held[k] = self.turn
                        entered.append("held/" + k)
            elif self.clears[0] == self.turn:
                entered.append("clear")
        return entered

    def finish(self, *, seed, score, ended):
        if self.points != score or (
            ended and (not self.turn or self.live_through == self.turn)
        ):
            raise ValueError("termination or score mismatch")
        return dict(
            seed=seed,
            score=score,
            drops=self.turn,
            gameover=bool(ended),
            total_mass=self.total,
            first_cycle_mass=self.first_cycle_mass,
            live_mass=self.live_mass,
            live_through=self.live_through,
            births=self.births.copy(),
            two_top_event=self.two_top_event,
            clears=self.clears.copy(),
            ready=self.ready.copy(),
            eligible=self.eligible.copy(),
            held=self.held.copy(),
        )


def alive_at(row, turn):
    if turn <= row["live_through"]:
        return True
    if row["gameover"]:
        return False
    return None


def labels(row):
    """Two separate tasks. Report zero-lag entries explicitly.

    Reached = held at a live boundary (or cleared and still live) by h.
    Sustained = also alive h drops after entry. For right-censoring return
    None whenever the answer is unknowable. Never require survival past h.
    """
    targets = row["held"].copy()
    if row["clears"] and alive_at(row, row["clears"][0]):
        targets["clear"] = row["clears"][0]
    for i, target in enumerate(ORDER):
        starts = {
            "eligible": row["eligible"].get("WW" if target == "clear" else target)
        }
        if i:
            starts["previous"] = row["held"].get(ORDER[i - 1])
        for origin, at in starts.items():
            if at is None:
                continue
            hit = targets.get(target)
            if hit is not None and hit < at:
                raise ValueError("milestone order mismatch")
            for h in WINDOWS:
                live = alive_at(row, at + h)
                reached = (
                    True
                    if hit is not None and hit <= at + h
                    else (None if live is None else False)
                )
                yield dict(
                    origin=origin,
                    target=target,
                    at=at,
                    horizon=h,
                    immediate=hit == at,
                    reached=reached,
                    alive=live,
                    sustained=(False if reached is False else live),
                )


def summarize(rows):
    """Use common seed IDs for counts. Pooled games are descriptive, not iid."""
    if not rows:
        raise ValueError("empty stage panel")
    stages = {}
    for name, threshold in LIMITS.items():
        n = sum(name in r["eligible"] for r in rows)
        waits = [
            r["held"][name] - r["eligible"][name] for r in rows if name in r["held"]
        ]
        stages[name] = dict(
            threshold=threshold,
            through_last=sum(name in r["ready"] for r in rows),
            eligible=n,
            held=len(waits),
            rate=len(waits) / n if n else None,
            median_extra=median(waits) if waits else None,
        )
    group = defaultdict(Counter)
    for r in rows:
        for q in labels(r):
            a = group[(q["origin"], q["target"], q["horizon"])]
            a["entries"] += 1
            a["immediate"] += q["immediate"]
            for what in ("alive", "reached", "sustained"):
                a[what] += int(q[what] is True)
                a[what + "_censored"] += int(q[what] is None)
    return dict(
        games=len(rows),
        seeds=len({r["seed"] for r in rows}),
        max_mass=max(r["first_cycle_mass"] for r in rows),
        max_live_mass=max(r["live_mass"] for r in rows),
        censored=sum(not r["gameover"] for r in rows),
        birth_games=sum(bool(r["births"]) for r in rows),
        two_top_events=sum(r["two_top_event"] is not None for r in rows),
        clear_games=sum(bool(r["clears"]) for r in rows),
        first_clear_live=sum(
            bool(r["clears"]) and alive_at(r, r["clears"][0]) is True for r in rows
        ),
        stages=stages,
        windows=[
            dict(origin=a, target=b, horizon=c, **d)
            for (a, b, c), d in sorted(group.items())
        ],
    )


def from_episode(entry):
    """Rebuild from sealed policy traces, with no simulator calls or future inputs."""
    g, t = entry["game"], entry["replay"]
    n = g["drops"]
    if (
        t["seed"] != g["seed"]
        or any(
            len(t[k]) != n for k in ("tokens", "scores", "actions", "ticks", "hashes")
        )
        or sum(t["ticks"]) != g["ticks"]
    ):
        raise ValueError("incomplete sealed trajectory")
    by_turn = defaultdict(list)
    for event in t["merges"]:
        k = event["kind"]
        i = event["drop"]
        if (
            not 1 <= i <= n
            or event["clear"] != (event["child"] is None)
            or (event["clear"] and k != 10)
        ):
            raise ValueError("invalid sealed merge")
        by_turn[i].append(
            dict(
                event,
                input_type=10 if event["clear"] else k - 1,
                result_type=None if event["clear"] else k,
                result_id=event["child"],
            )
        )
    ended = g["termination_reason"] == "gameover"
    ledger = StageLedger()
    for i, token in enumerate(t["tokens"], 1):
        # Outer limits do not make a physical terminal. A native truncation does.
        live = i < n or (not ended and g["simulator_reason"] is None)
        ledger.step(token, by_turn[i], live=live)
        if ledger.points != t["scores"][i - 1]:
            raise ValueError("per-turn replay score mismatch")
    if (
        bool(ledger.births) != g["watermelon"]
        or len(ledger.clears) != g["number_removed"]
        or len(ledger.seen) != g["merges"]
    ):
        raise ValueError("sealed event counts mismatch")
    return ledger.finish(seed=g["seed"], score=g["score"], ended=ended)
