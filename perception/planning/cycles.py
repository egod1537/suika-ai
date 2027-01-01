"""Nonterminal, event-sourced cycle boundaries and visible residual geometry."""

import math

import numpy as np


def world_objects(ob, p):
    a = ob["objects"][ob["object_mask"]]
    return np.column_stack(
        (a[:, 0] * p.width, a[:, 1] * p.height, a[:, 4 : 4 + p.K].argmax(1))
    )


def geometry(objects, p, env):
    """Lengths in simulator units. Occupancy sums disk areas and may overcount overlap."""
    a = np.asarray(objects, dtype=float).reshape(-1, 3)
    ylimit = env["danger_line"]
    if not len(a):
        return dict(height=0.0, occupancy=0.0, open_width=p.width, clearance=ylimit)
    r = np.asarray(p.radii)[a[:, 2].astype(int)]
    height = float((a[:, 1] + r).max())
    n = env["profile_columns"]
    points = (np.arange(n) + 0.5) * (p.width / n)
    d = r[:, None] ** 2 - (a[:, 0:1] - points) ** 2
    top = np.where(d >= 0, a[:, 1:2] + np.sqrt(d.clip(0)), 0).max(0)
    empty = top <= ylimit - env["reserve_open"]
    edges = np.flatnonzero(np.diff(np.r_[False, empty, False].astype(int)))
    return dict(
        height=height,
        occupancy=float(math.pi * (r @ r) / (p.width * ylimit)),
        open_width=float((edges[1::2] - edges[::2]).max(initial=0) * p.width / n),
        clearance=ylimit - height,
    )


def quality(g, p, env, weights):
    if not math.isclose(sum(weights), 1.0) or min(weights) < 0:
        raise ValueError("potential weights")
    return float(
        np.clip(
            [
                g["clearance"] / env["danger_line"],
                1 - g["occupancy"],
                g["open_width"] / p.width,
            ],
            0,
            1,
        )
        @ weights
    )


def is_double(m, p):
    return (
        m["input_type"] == p.K - 1
        and m["result_type"] is None
        and m["result_id"] is None
    )


def event_key(m):
    return (m["tick"], min(m["first"], m["second"]), max(m["first"], m["second"]))


class Cycles:
    """Partial tail is retained even when there were no completed cycles."""

    def __init__(self, episode, model, p, env):
        self.episode = episode
        self.model = model
        self.p = p
        self.env = env
        self.seen = set()
        self.start = (0, 0, 0, 0)
        self.first = None
        self.score = 0
        self.rows = []
        self.highest = -1
        self.merges = 0

    def finish(self, tick, drops, decisions, status, board=None, value=None):
        t, d, a, score = self.start
        self.rows.append(
            dict(
                episode_id=self.episode,
                cycle_id=len(self.rows),
                model_version=self.model,
                start_tick=t,
                end_tick=tick,
                start_drop=d,
                end_drop=drops,
                start_decision=a,
                end_decision=decisions,
                ticks=tick - t,
                drops=drops - d,
                decisions=decisions - a,
                score_delta=self.score - score,
                status=status,
                first_watermelon=self.first,
                residual=geometry(board, self.p, self.env)
                if board is not None
                else None,
                residual_objects=board,
                value_before_action=value,
                trajectory=[max(0, a - 1), decisions],
            )
        )
        self.start = (tick, drops, decisions, self.score)
        self.first = None

    def step(self, info, i, value=None):
        boards = {b["tick"]: b["objects"] for b in info["removal_boards"]}
        for m in info["merge_events"]:
            key = event_key(m)
            if key in self.seen:
                continue
            self.seen.add(key)
            self.merges += 1
            self.score += m["points"]
            if m["result_type"] is not None:
                self.highest = max(self.highest, m["result_type"])
                if m["result_type"] == self.p.K - 1 and self.first is None:
                    self.first = [m["x"] / self.p.width, m["y"] / self.p.height]
            elif is_double(m, self.p):
                self.finish(
                    m["tick"], info["turn"], i, "success", boards[m["tick"]], value
                )
        if self.score != info["score"]:
            raise ValueError("cycle score mismatch")
