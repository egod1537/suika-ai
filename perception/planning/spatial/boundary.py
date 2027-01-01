"""Public two-drop beam with eight physical calls reserved for narrow boundaries.

No training trajectory is consulted here. The CLI below runs the policy on one
selected case separately. Every simulated drop consumes a call, including the
moves used for local sensitivity.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import psutil

from perception.data.schemas import write_json
from planning.state import same, seed_for

from .interval_proposals import reserve_proposals
from .motion_key import landing_key
from .next_search import (
    BEAM,
    BUDGET,
    CHILDREN,
    PRIOR,
    WIDTH,
    proposals,
    rank,
    select,
    survivors,
    tail_values,
)
from .search import DEFAULT, potential

REPLIES = 10
LOCAL = 8
assert WIDTH + BEAM * REPLIES + LOCAL == BUDGET


def projected_contact(ob, p, x):
    """First static contact proxy in the direction of fall. Does not predict bounces."""
    k = int(ob["global"][: p.S].argmax())
    best = (p.radii[k], -1, 0.0)
    for r in ob["objects"][ob["object_mask"]]:
        j = int(r[4:].argmax())
        ox = float(r[0]) * p.width
        d = (p.radii[k] + p.radii[j]) ** 2 - (ox - x) ** 2
        if d >= 0:
            best = max(best, (float(r[1]) * p.height + np.sqrt(d), j, ox))
    return best[1], round(best[2] / min(p.radii) * 5)


def midpoint(probes, legal, preview):
    """Bisect neighbouring replies where the chain, live status or projected contact changes."""
    xs = sorted(probes)
    priority = []
    for x, y in zip(xs, xs[1:]):
        if y == x + 1:
            continue
        a, b = probes[x], probes[y]
        if a["terminal"] and b["terminal"]:
            continue
        signatures = (
            a["chain"] != b["chain"],
            a["touch"] != b["touch"],
            a["terminal"] != b["terminal"],
        )
        if not any(signatures):
            continue
        actions = [i for i in range(x + 1, y) if legal[i]]
        if not actions:
            continue
        z = min(actions, key=lambda i: abs(i - (x + y) * 0.5))
        # A boundary that changes whether NEXT is consumed has special value.
        consumed = (preview in a["chain"]) != (preview in b["chain"])
        priority.append(
            ((consumed, *signatures, max(a["first"], b["first"]), y - x), z)
        )
    return max(priority, key=lambda v: v[0])[1] if priority else None


def contact_intervals(probes, legal):
    """Split two viable contact changes even when the endpoint scores agree."""
    intervals = []
    xs = sorted(probes)
    for x, y in zip(xs, xs[1:]):
        a, b = probes[x], probes[y]
        if a["terminal"] or b["terminal"] or a["touch"] == b["touch"]:
            continue
        possible = [i for i in range(x + 1, y) if legal[i]]
        if not possible:
            continue
        z = min(possible, key=lambda i: abs(i - (x + y) * 0.5))
        # Two different contacts producing the same chain warrant an interior check.
        priority = (
            a["chain"] == b["chain"],
            min(a["first_raw"], b["first_raw"]),
            y - x,
            min(a["touch"][0], b["touch"][0]),
        )
        intervals.append((priority, z))
    return [z for _, z in sorted(intervals, key=lambda r: r[0], reverse=True)]


def target_position(ob, p, grid):
    """Realign NEXT with the highest exposed matching fruit, then use both shoulders."""
    kind = int(ob["global"][: p.S].argmax())
    rows = ob["objects"][ob["object_mask"]]
    matched = [r for r in rows if r[4:].argmax() == kind]
    available = np.flatnonzero(ob["action_mask"])
    if matched:
        best = max(matched, key=lambda r: float(r[1]))
        x = float(best[0]) * p.width
        direct = [i for i in available if projected_contact(ob, p, grid[i])[0] == kind]
        if direct:
            return int(min(direct, key=lambda i: abs(grid[i] - x)))
    return int(available[len(available) // 2])


def refine(
    world,
    p,
    plan_seed,
    *,
    hold=16,
    reply_hold=None,
    mode="projected",
    cfg=DEFAULT,
    contact=False,
    reserve=0,
    local=True,
    shared=None,
):
    """Charge every probe. Paired diagnostics may share identical transitions."""
    from merge_sim import Simulator

    from experiment_runtime.studies import CLASSIC

    from .selected import PROFILE

    if reply_hold is None:
        reply_hold = hold
    if contact and not local:
        raise ValueError("contact bisection needs the local budget")
    reply_width = REPLIES if local else CHILDREN
    extra = LOCAL if local else 0
    if (
        p.actions not in (64, 512)
        or hold < 0
        or reply_hold < 0
        or world.is_finished()
        or not world.can_drop()
    ):
        raise ValueError("invalid Classic decision")
    t0 = time.perf_counter()
    ob = world.observe()
    pre = world.state_hash()
    snap = world.snapshot("exact")
    branch = Simulator(str(PROFILE if p.actions == 64 else CLASSIC))
    if world.config_hash != branch.config_hash:
        raise ValueError("mismatched game profile")
    grid = [world.action_position(i) for i in range(p.actions)]
    preview = int(ob["global"][p.S : 2 * p.S].argmax())
    danger = world.frame_state()["danger_line"]
    start = potential(ob, p, danger, cfg)
    stats = dict(
        calls=0, reused=0, first_calls=0, second_calls=0, ticks=0, restore_s=0.0
    )
    branches = {}
    states = {}

    def move(parent, a, depth, base, first_action=None):
        if stats["calls"] >= BUDGET:
            raise AssertionError("simulation cap")
        key = (p.config_hash, pre, plan_seed, hold, reply_hold, first_action, a)
        if shared is not None and key in shared:
            stats["reused"] += 1
            leaf, r, dead, chain, ticks, next_state = shared[key]
        else:
            t = time.perf_counter()
            branch.restore(parent)
            if depth == 1:
                branch.reseed_future(seed_for("spatial-chance", plan_seed))
            stats["restore_s"] += time.perf_counter() - t
            leaf, r, term, cut, info = branch.step_classic_interval(
                drop_bin=a, hold_ticks=hold if depth == 1 else reply_hold
            )
            if info["error"]:
                raise ValueError("invalid transition")
            dead = term or cut
            chain = tuple(m["input_type"] for m in info["merge_events"])
            ticks = info["physics_ticks"]
            next_state = branch.snapshot("exact") if depth == 1 and not dead else None
            leaf["global"][p.S : 2 * p.S] = 0
            if shared is not None:
                shared[key] = (leaf, r, dead, chain, ticks, next_state)
        stats["calls"] += 1
        stats["first_calls" if depth == 1 else "second_calls"] += 1
        stats["ticks"] += ticks
        tail = tail_values([leaf], p, danger, depth, cfg)
        value = float(rank([base + r], [dead], tail, start, cfg.potential_scale)[0])
        return leaf, int(r), dead, chain, value, next_state

    def probe(a, stage):
        if a in branches:
            raise ValueError("duplicate first action")
        after, r, terminal, chain, v, next_state = move(snap, a, 1, 0)
        if not terminal and int(after["global"][: p.S].argmax()) != preview:
            raise ValueError("NEXT prefix changed")
        data = dict(
            action=a,
            x=grid[a],
            stage=stage,
            first_raw=r,
            terminal=terminal,
            chain=chain,
            touch=projected_contact(ob, p, grid[a]),
            first=v,
            live_replies=0,
            replies=[],
            value=v,
            second=None,
        )
        if not terminal:
            # Classic's legal x grid is constant. Use the simulated child mask.
            choices = proposals(
                world, after, p, reply_width, seed_for("next-tie", plan_seed, a)
            )
            states[a] = (next_state, after, choices)
        branches[a] = data
        return data

    def follow(a, actions):
        q = branches[a]
        for b in actions:
            if b in [r["action"] for r in q["replies"]]:
                raise ValueError("duplicate reply")
            _, r, end, chain, v, _ = move(states[a][0], b, 2, q["first_raw"], a)
            q["replies"].append(
                dict(action=b, raw=r, terminal=end, chain=chain, value=v)
            )
        live = [r for r in q["replies"] if not r["terminal"]]
        reply = max(live or q["replies"], key=lambda r: r["value"])
        q.update(
            second=reply["action"],
            live_replies=len(live),
            value=PRIOR * q["first"] + (1.0 - PRIOR) * reply["value"],
            best_cumulative_raw=q["first_raw"] + reply["raw"],
        )

    options = reserve_proposals(world, ob, p, plan_seed, reserve=reserve)
    first = [probe(a, "grid") for a in options]
    chosen = survivors(
        [q["first"] for q in first],
        [q["terminal"] for q in first],
        [
            landing_key(states[a][1], p, danger, mode) if a in states else ()
            for a in options
        ],
        BEAM,
    )
    pool = []
    for i in chosen:
        q = first[i]
        if not q["terminal"]:
            follow(q["action"], states[q["action"]][2])
        pool.append(q)
    before = select(pool)["action"]
    local_start = stats["calls"]
    if contact:
        for a in contact_intervals(branches, ob["action_mask"])[:2]:
            q = probe(a, "contact")
            if not q["terminal"]:
                response = states[a][1]
                center = target_position(response, p, grid)
                bins = [
                    i
                    for i in (center, center - 1, center + 1)
                    if 0 <= i < p.actions and response["action_mask"][i]
                ]
                follow(a, bins)
                pool.append(q)
    # Deterministic bisections, then immediate neighbours of the best two-drop move.
    for i in range(4):
        if stats["calls"] - local_start > extra - 2 or all(q["terminal"] for q in pool):
            break
        winner = select(pool)
        nearby = [
            a
            for a in (winner["action"] - 1, winner["action"] + 1)
            if 0 <= a < p.actions and ob["action_mask"][a] and a not in branches
        ]
        a = (
            midpoint(branches, ob["action_mask"], preview)
            if i < 2 or not nearby
            else nearby[0]
        )
        if a is None:
            if not nearby:
                break
            a = nearby[0]
        q = probe(a, "local")
        if not q["terminal"]:
            follow(a, [target_position(states[a][1], p, grid)])
            pool.append(q)
    # Unused local calls can check adjacent second moves, never a hidden third token.
    while stats["calls"] - local_start < extra:
        winner = select(pool)
        a, b = winner["action"], winner["second"]
        if b is None:
            break
        used = {v["action"] for v in winner["replies"]}
        available = [
            int(x) for x in np.flatnonzero(states[a][1]["action_mask"]) if x not in used
        ]
        if not available:
            break
        follow(a, [min(available, key=lambda x: abs(x - b))])
    winner = select(pool)
    if world.state_hash() != pre or not same(ob, world.observe()):
        raise ValueError("planner changed live state")
    return winner["action"], dict(
        **stats,
        preview=preview,
        action=winner["action"],
        second=winner["second"],
        coarse=before,
        contact=contact,
        reserve=reserve,
        reply_width=reply_width,
        local_calls=stats["calls"] - local_start,
        probes=list(branches.values()),
        elapsed_s=time.perf_counter() - t0,
        mode=mode,
        hold=hold,
        reply_hold=reply_hold,
    )


if __name__ == "__main__":
    from .selected import root

    ap = argparse.ArgumentParser()
    ap.add_argument("--contact", action="store_true")
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/ai-study"))
    args = ap.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    w, p, src = root()
    args.folder.mkdir(exist_ok=True, parents=True)
    runs = []
    for hold in (28, 16):
        for mode in ("position", "projected"):
            a, r = refine(
                w,
                p,
                seed_for("boundary-study-v1", 0),
                hold=hold,
                mode=mode,
                contact=args.contact,
            )
            print(mode, hold, r["coarse"], a, r["second"], r["calls"], flush=True)
            runs.append(r)
    write_json(
        args.folder / ("contact.json" if args.contact else "boundary.json"),
        dict(usage=src["usage"], runs=runs),
    )
