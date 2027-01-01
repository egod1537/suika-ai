"""Bounded Classic MCTS. Search RNG never depends on the actual episode seed."""

import numpy as np

from .cycles import geometry, is_double, quality, world_objects
from .search import Options, choose, search
from .state import InvalidPhysics, seed_for


def strategy(ob, p, study):
    env = study["env"]
    a = world_objects(ob, p)
    s = study["search"]
    if not len(a):
        return 0.0
    g = geometry(a, p, env)
    r = np.asarray(p.radii)[a[:, 2].astype(int)]
    large = a[:, 2] >= p.K - 2
    # Symmetric proximity to a low corner. A pair on opposite sides gets more room.
    closeness = np.minimum(a[:, 0] - r, p.width - a[:, 0] - r)
    low = np.clip(1 - (closeness + a[:, 1] - r) / p.width, 0, 1) * large
    left = low[a[:, 0] < p.width / 2].max(initial=0)
    right = low[a[:, 0] >= p.width / 2].max(initial=0)
    corner = (left + right + min(left, right)) / 3.0
    i, j = np.where(np.triu(a[:, None, 2] == a[None, :, 2], k=1))
    delta = a[j, :2] - a[i, :2]
    gap = np.linalg.norm(delta, axis=-1) - r[i] - r[j]
    valid = gap <= s["rank_gap"]
    i, j, delta = i[valid], j[valid], delta[valid]
    access = 0.0
    if len(i):
        rel = a[None, :, :2] - a[i, None, :2]
        t = (delta[:, None] * rel).sum(-1) / np.maximum(
            (delta**2).sum(1, keepdims=True), 1e-6
        )
        blocked = (
            (t > 0)
            & (t < 1)
            & (
                np.linalg.norm(rel - t[:, :, None] * delta[:, None], axis=-1)
                < r[None, :]
            )
        )
        others = (np.arange(len(a)) != i[:, None]) & (np.arange(len(a)) != j[:, None])
        access = float(np.count_nonzero(~(blocked & others).any(-1)) / len(a))
    margin = float(np.clip(g["clearance"] / env["danger_line"], -1, 1))
    return (
        s["risk"] * margin
        + s["space"] * (g["open_width"] / p.width - g["occupancy"])
        + s["corner"] * corner
        + s["access"] * access
    )


class Planner:
    def __init__(self, study, episode):
        self.study = study
        self.episode = episode
        s = study["search"]
        self.opt = Options(
            **{
                k: s[k]
                for k in (
                    "simulations",
                    "horizon",
                    "rollout",
                    "c",
                    "width",
                    "tick_limit",
                    "common_random",
                )
            },
            heuristic=study["experiment"].get("criterion") == "strategy",
        )
        self.sims = self.depth = self.ticks = 0
        self.restore_ms = 0.0
        self.seed = study["seeds"]["teacher"]

    def __call__(self, env, p, decision, deadline):
        study = self.study

        def move(branch, action):
            ob, r, terminated, truncated, info = branch.step_classic_interval(
                drop_bin=action, hold_ticks=study["env"]["fixed_hold_ticks"]
            )
            if info["error"]:
                raise InvalidPhysics("invalid branch")
            if self.opt.heuristic:
                s = study["search"]
                if terminated:
                    r += s["strategy_terminal"]
                for board in info["removal_boards"]:
                    g = geometry(board["objects"], p, study["env"])
                    r += s["double"] + s["residual"] * quality(
                        g, p, study["env"], study["reward"]["potential"]
                    )
                if len(info["removal_boards"]) != sum(
                    is_double(m, p) for m in info["merge_events"]
                ):
                    raise ValueError("residual count")
            return ob, r, terminated, truncated, info

        result = search(
            env,
            p,
            self.opt,
            seed_for("study-teacher", self.seed, self.episode, decision),
            deadline=deadline,
            transition=move,
            estimate=lambda ob, p: strategy(ob, p, study),
        )
        self.sims += result["completed"]
        self.ticks += result["ticks"]
        self.restore_ms += result["restore_ms"] + result["snapshot_ms"]
        if result["invalid"]:
            raise InvalidPhysics("invalid search path")
        if result["completed"] != self.opt.simulations:
            return None
        self.depth += result["depth"]
        if study["experiment"]["kind"] == "teacher":
            self.root_targets = {
                k: result[k]
                for k in ("visits", "completed", "total", "square", "prior")
            }
        return choose(result)
