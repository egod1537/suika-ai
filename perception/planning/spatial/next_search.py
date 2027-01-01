"""AI-study 01, Classic fixed-16. Only the public NEXT can be played at depth two.

Search uses a private clone reseeded with an independent planner stream. The
preview after NEXT is integrated out of the leaf score. No additional search
is performed by a trained policy.
"""

import time

import numpy as np

from planning.state import same, seed_for

from .batch import extract
from .futures import step
from .search import DEFAULT, SCALE, potential

WIDTH, BEAM, CHILDREN = 16, 4, 12
BUDGET = WIDTH + BEAM * CHILDREN
PRIOR = 0.15


def proposals(env, ob, p, width, tie):
    """Half a grid, then exposed matching fruit and shoulders, then largest gaps."""
    legal = np.flatnonzero(ob["action_mask"])
    if width < 2 or not len(legal):
        raise ValueError("no legal drop")
    width = min(len(legal), width)
    kind = int(ob["global"][: p.S].argmax())
    radius = p.radii[kind]
    positions = np.linspace(
        env.action_position(0), env.action_position(p.actions - 1), p.actions
    )[legal]
    chosen = (
        np.linspace(0, len(legal) - 1, max(1, width // 2)).round().astype(int).tolist()
    )
    rows = ob["objects"][ob["object_mask"]]
    matches = sorted(
        ((float(r[1]), float(r[0]) * p.width) for r in rows if r[4:].argmax() == kind),
        key=lambda v: (-v[0], v[1]),
    )
    for _, x in matches:
        for target in (x, x - radius, x + radius):
            i = int(np.abs(positions - target).argmin())
            if i not in chosen and len(chosen) < width:
                chosen.append(i)
        if len(chosen) == width:
            break
    while len(chosen) < width:
        gap = np.abs(legal[:, None] - legal[chosen]).min(1)
        chosen.append(int(gap.argmax()))
    options = legal[chosen].tolist()
    np.random.default_rng(seed_for("spatial-tie", tie)).shuffle(options)
    return options


def landing(ob, p):
    """Object order and IDs do not make a landing different. Use 1/5 of the minimum radius."""
    unit = min(p.radii) / 5
    rows = ob["objects"][ob["object_mask"]]
    return tuple(
        sorted(
            (
                int(r[4:].argmax()),
                round(float(r[0]) * p.width / unit),
                round(float(r[1]) * p.height / unit),
            )
            for r in rows
        )
    )


def tail_values(boards, p, danger, depth, cfg):
    """The just-revealed preview never enters the decision as a known fact."""
    if depth not in (1, 2):
        raise ValueError("only one public NEXT")
    batch = {
        k: np.stack([b[k] for b in boards])
        for k in ("objects", "object_mask", "global")
    }
    batch["global"][:, p.S : 2 * p.S] = 0
    w = np.asarray(cfg.weights)
    if depth == 1:
        # Known NEXT is now the current token, with no new preview.
        return extract(batch, p, danger, cfg)[0] @ w
    # Average accessibility over every spawn type, uniformly for Classic.
    batches = {k: np.repeat(q, p.S, axis=0) for k, q in batch.items()}
    batches["global"][:, : p.S] = np.tile(np.eye(p.S), (len(boards), 1))
    return (extract(batches, p, danger, cfg)[0] @ w).reshape(
        len(boards), p.S
    ) @ np.asarray(p.spawn)


def rank(raw, terminal, tail, start, weight):
    """A cumulative score is always measured relative to the same starting board."""
    return np.asarray(raw, float) / SCALE + weight * (
        np.where(terminal, 0.0, tail) - start
    )


def survivors(scores, end, keys, limit):
    """Stable order on ties. Use last scoring moves only when no move survives."""
    order = np.argsort(-np.asarray(scores), kind="stable").tolist()
    viable = [i for i in order if not end[i]]
    if not viable:
        return order[:1]
    seen = set()
    selected = []
    for i in viable:
        if keys[i] not in seen:
            seen.add(keys[i])
            selected.append(i)
            if len(selected) == limit:
                break
    return selected


def select(branches):
    """Drop branches with no live reply when another branch has one."""
    feasible = [b for b in branches if b["live_replies"]]
    return max(feasible or branches, key=lambda b: b["value"])


def search_next(world, p, plan_seed, *, enabled=True, cfg=DEFAULT):
    from merge_sim import Simulator

    from experiment_runtime.studies import CLASSIC

    t0 = time.perf_counter()
    if not world.can_drop() or world.is_finished():
        raise ValueError("expected live root")
    ob = world.observe()
    before = world.state_hash()
    preview = int(ob["global"][p.S : 2 * p.S].argmax())
    danger = world.frame_state()["danger_line"]
    start = potential(ob, p, danger, cfg) if enabled else 0.0
    weight = cfg.potential_scale if enabled else 0.0
    branch = Simulator(CLASSIC)
    stats = dict(clones=1, ticks=0, calls=0, restore_s=0.0, physics_s=0.0, eval_s=0.0)

    def evaluate(snapshot, actions, depth, base):
        boards, raw, ends, states = [], [], [], []
        for a in actions:
            t = time.perf_counter()
            branch.restore(snapshot)
            if depth == 1:
                branch.reseed_future(seed_for("spatial-chance", plan_seed))
            stats["restore_s"] += time.perf_counter() - t
            t = time.perf_counter()
            obs, r, term, trunc, info = step(branch, a)
            stats["physics_s"] += time.perf_counter() - t
            stats["ticks"] += info["physics_ticks"]
            stats["calls"] += 1
            boards.append(obs)
            raw.append(base + r)
            ends.append(term or trunc)
            if depth == 1:
                if (
                    not (term or trunc)
                    and int(obs["global"][: p.S].argmax()) != preview
                ):
                    raise ValueError("different public NEXT")
                states.append(
                    None
                    if term or trunc
                    else (
                        branch.snapshot("exact"),
                        proposals(
                            branch, obs, p, CHILDREN, seed_for("next-tie", plan_seed, a)
                        ),
                    )
                )
        t = time.perf_counter()
        tail = (
            tail_values(boards, p, danger, depth, cfg)
            if enabled
            else np.zeros(len(boards))
        )
        values = rank(raw, ends, tail, start, weight)
        stats["eval_s"] += time.perf_counter() - t
        return boards, raw, ends, states, values

    first = proposals(world, ob, p, WIDTH, plan_seed)
    boards, raw, ends, states, values = evaluate(world.snapshot("exact"), first, 1, 0)
    keys = [landing(b, p) for b in boards]
    shortlist = survivors(values, ends, keys, BEAM)
    branches = []
    for i in shortlist:
        item = dict(
            action=first[i],
            first_raw=raw[i],
            first=float(values[i]),
            live_replies=0,
            replies=0,
            second=None,
            terminal=bool(ends[i]),
            value=float(values[i]),
        )
        if not ends[i]:
            parent, actions = states[i]
            _, cumulative, dead, _, scores = evaluate(parent, actions, 2, raw[i])
            j = survivors(scores, dead, actions, 1)[0]
            item.update(
                live_replies=len(actions) - sum(dead),
                replies=len(actions),
                second=actions[j],
                cumulative_raw=cumulative[j],
                cumulative=float(scores[j]),
                value=float(PRIOR * values[i] + (1 - PRIOR) * scores[j]),
            )
        branches.append(item)
    choice = select(branches)
    if before != world.state_hash() or not same(ob, world.observe()):
        raise AssertionError("root changed")
    if not 1 <= stats["calls"] <= BUDGET:
        raise AssertionError("search budget")
    return choice["action"], dict(
        **stats,
        simulations=stats["calls"],
        nodes=stats["calls"] + 1,
        first_candidates=len(first),
        first_live=len(first) - sum(ends),
        beam=len(branches) if not all(ends) else 0,
        preview=preview,
        branches=branches,
        elapsed_s=time.perf_counter() - t0,
    )
