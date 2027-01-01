"""Offline replay of the silhouette seen immediately before a fixed drop."""

from collections import Counter

import numpy as np

from .cycles import world_objects


def choice(board, p, current, following, legal, points, action, radius):
    """Group the recorded action by static, public circle geometry.

    Heights give the centre of the held fruit at first vertical contact.
    No velocity, hidden contact graph, branch simulation or future score is used.
    Equal-height objects remain a set. A selected column with a tied obstacle
    counts as exposed but cannot be called robust.
    """
    obj = np.asarray(board, dtype=float).reshape(-1, 3)
    active = np.asarray(legal)
    x = np.asarray(points, dtype=float)
    if (
        active.dtype != bool
        or active.shape != (p.actions,)
        or x.shape != active.shape
        or not np.isfinite(x).all()
        or not np.all(np.diff(x) > 0)
        or not 0 <= action < p.actions
        or not active[action]
        or current not in range(p.S)
        or following not in range(p.S)
        or not 0 < radius <= 0.5
        or not np.isfinite(obj).all()
        or not np.all(
            (obj[:, 2] >= 0) & (obj[:, 2] < p.K) & (obj[:, 2] == np.floor(obj[:, 2]))
        )
    ):
        raise ValueError("invalid choice geometry")
    if not len(obj):
        return "empty", dict(
            same_available=0,
            robust_available=0,
            clear_next=0,
            touched_next=0,
            low=1,
            excess=0.0,
            exposed_bins=0,
        )

    k = obj[:, 2].astype(int)
    radii = np.asarray(p.radii)[k]
    offset2 = np.square(x[:, None] - obj[None, :, 0])

    def face(kind):
        r = p.radii[kind]
        span2 = np.square(r + radii)[None, :] - offset2
        peak = np.where(
            span2 > 0, obj[None, :, 1] + np.sqrt(span2.clip(min=0)), -np.inf
        )
        top = np.maximum(r, peak.max(1))
        exposed = peak >= top[:, None] - 1e-5 * p.height
        return top, exposed

    height, surface = face(current)
    same = k == current
    matched = active & surface[:, same].any(1)
    alone = matched & ~surface[:, ~same].any(1)
    # Count exposed bins inside the neighbourhood in O(A log A) time.
    # Wall clipping excludes unreachable positions from the neighbourhood.
    l = np.searchsorted(x, x - radius - 1e-9)
    r = np.searchsorted(x, x + radius + 1e-9, side="right")
    obstacles = np.concatenate(([0], np.cumsum(active & ~alone)))
    robust = alone & (obstacles[r] == obstacles[l])
    if matched[action]:
        group = "direct_wide" if robust[action] else "direct_edge"
    elif matched.any():
        group = "passed"
    else:
        group = "covered" if same.any() else "absent"
    # The public next type is evaluated on the *unchanged* board. This is an
    # overlap indicator, not a prediction that its route will stay open.
    next_face = surface if following == current else face(following)[1]
    next_match = active & next_face[:, k == following].any(1)
    excess = float(height[action] - height[active].min())
    return group, dict(
        same_available=int(matched.any()),
        robust_available=int(robust.any()),
        clear_next=int(next_match.any()),
        touched_next=int(next_match[action]),
        low=int(excess <= radius),
        excess=excess,
        exposed_bins=int(matched.sum()),
    )


class ChoiceAudit:
    def __init__(self, env, profile, radius):
        self.p = profile
        self.points = np.asarray(
            [env.action_position(i) for i in range(profile.actions)]
        )
        self.radius = radius
        self.groups = {}
        self.current = None

    def observe(self, obs, action):
        p = self.p
        shown = np.asarray(obs["global"][: 2 * p.S]).reshape(2, p.S)
        if (
            self.current is not None
            or not np.all((shown == 0) | (shown == 1))
            or not (shown.sum(1) == 1).all()
        ):
            raise ValueError("missing preview or previous outcome")
        current, following = map(int, shown.argmax(1))
        group, geom = choice(
            world_objects(obs, p),
            p,
            current,
            following,
            obs["action_mask"],
            self.points,
            action,
            self.radius,
        )
        self.current = current
        self.group = group
        self.groups.setdefault(group, Counter()).update(geom)

    def outcome(self, info, score, risky):
        if self.current is None:
            raise ValueError("no previous choice")
        events = info["merge_events"]
        self.groups[self.group].update(
            n=1,
            # Other fruits of the same type may have merged during the action.
            same_step=int(any(m["input_type"] == self.current for m in events)),
            any_merge=int(bool(events)),
            chain=int(len(events) >= 2),
            risk=int(risky),
            score=int(score),
        )
        self.current = None

    def summary(self, drops, score):
        if (
            self.current is not None
            or sum(g["n"] for g in self.groups.values()) != drops
            or sum(g["score"] for g in self.groups.values()) != score
        ):
            raise ValueError("choice totals do not cover the trace")
        return {k: dict(v) for k, v in self.groups.items()}
