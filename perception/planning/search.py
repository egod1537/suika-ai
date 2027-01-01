"""Reference decision/chance tree. Only completed paths are backed up."""

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .state import (
    InvalidPhysics,
    candidates,
    leaf,
    same,
    seed_for,
    step,
    validate_observation,
)


@dataclass(frozen=True)
class Options:
    simulations: int = 64
    horizon: int = 4
    rollout: int = 1
    c: float = 12.0
    width: int | None = None
    heuristic: bool = True
    node_limit: int = 3500
    bytes_limit: int = 32 * 1024**2
    tick_limit: int = 2_000_000
    mode: str = "fast"
    common_random: bool = False
    prior: bool = False
    value: bool = False

    def __post_init__(self):
        if not (
            1 <= self.simulations <= 16384
            and 1 <= self.horizon <= 16
            and 0 <= self.rollout < self.horizon
            and self.mode in ("fast", "exact")
            and self.c >= 0
            and (self.width is None or self.width >= 1)
            and self.node_limit > 0
            and self.bytes_limit > 1024
            and self.tick_limit > 0
        ):
            raise ValueError("search budget")


@dataclass(slots=True)
class Chance:
    token: int
    n: int = 0
    child: object = None


@dataclass(slots=True)
class Edge:
    action: int
    prior: float
    n: int = 0
    total: float = 0.0
    square: float = 0.0
    reward_sum: float = 0.0
    outcomes: dict = field(default_factory=dict)

    @property
    def q(self):
        return self.total / self.n if self.n else 0.0


@dataclass(slots=True)
class Decision:
    actions: list
    priors: dict
    n: int = 0
    edges: dict = field(default_factory=dict)

    def select(self, opt):
        if len(self.edges) < len(self.actions):
            a = self.actions[len(self.edges)]
        elif opt.prior:
            mult = opt.c * math.sqrt(max(1, self.n))

            def score(a):
                e = self.edges.get(a)
                return (e.q if e else 0.0) + mult * self.priors[a] / (
                    1 + (e.n if e else 0)
                )

            a = max(self.actions, key=score)
        else:
            mult = opt.c * math.sqrt(math.log(max(1, self.n)))
            return max(self.edges.values(), key=lambda e: e.q + mult / math.sqrt(e.n))
        if a not in self.edges:
            self.edges[a] = Edge(a, self.priors[a])
        return self.edges[a]


def backup(path, v, discount=1.0):
    if not math.isfinite(v):
        raise FloatingPointError("non-finite value")
    for node, e, chance, reward in reversed(path):
        v = reward + discount * v
        node.n += 1
        e.n += 1
        e.total += v
        e.square += v * v
        e.reward_sum += reward
        chance.n += 1
    return v


def policy(visits, tau=1.0):
    if tau < 0:
        raise ValueError("temperature")
    counts = np.asarray(visits, dtype=np.float64)
    if not np.isfinite(counts).all() or counts.max() <= 0 or counts.min() < 0:
        raise ValueError("no visits")
    if tau == 0:
        return np.eye(len(counts))[counts.argmax()]
    scaled = (counts / counts.max()) ** (1 / tau)
    return scaled / scaled.sum()


def choose(stats, tau=0.0, rng=None):
    if tau == 0:
        return int(np.argmax(stats["visits"]))
    return int(rng.choice(len(stats["visits"]), p=policy(stats["visits"], tau)))


def summarize(root, n):
    visits = [0] * n
    total = [0.0] * n
    square = [0.0] * n
    outcomes = [{} for _ in range(n)]
    for a, e in root.edges.items():
        visits[a] = e.n
        total[a] = e.total
        square[a] = e.square
        outcomes[a] = {str(k): v.n for k, v in e.outcomes.items() if v.n}
    return dict(
        visits=visits,
        total=total,
        square=square,
        outcomes=outcomes,
        prior=[root.priors.get(i, 0.0) for i in range(n)],
    )


def merge(rows):
    if not rows:
        raise ValueError("empty result")
    n = len(rows[0]["visits"])
    if any(len(r["visits"]) != n for r in rows):
        raise ValueError("incompatible action spaces")
    result = {
        k: [sum(row[k][i] for row in rows) for i in range(n)]
        for k in ("visits", "total", "square")
    }
    result["outcomes"] = [{} for _ in range(n)]
    for r in rows:
        for i, x in enumerate(r["outcomes"]):
            target = result["outcomes"][i]
            for token, v in x.items():
                target[token] = target.get(token, 0) + v
    result["prior"] = rows[0]["prior"]
    for k in (
        "nodes",
        "ticks",
        "completed",
        "restore_ms",
        "steps_ms",
        "inference_ms",
        "invalid",
        "estimated_bytes",
        "snapshot_ms",
    ):
        result[k] = sum(r.get(k, 0) for r in rows)
    result["depth"] = max(r.get("depth", 0) for r in rows)
    return result


def root_view(stats, step_index, tick, score, action, board):
    visits = stats["visits"]
    q = [w / n if n else None for w, n in zip(stats["total"], visits, strict=True)]
    means = [v for v in q if v is not None]
    avg = sum(means) / len(means) if means else 0.0
    return dict(
        step=step_index,
        tick=tick,
        score=score,
        action=action,
        board=board,
        visits=visits,
        q=q,
        relative=[v - avg if v is not None else None for v in q],
        prior=stats["prior"],
        outcomes=stats["outcomes"],
        tree=stats.get("tree", []),
        depth=stats["depth"],
        nodes=stats["nodes"],
        simulations=stats["completed"],
        latency_ms=stats.get("latency_ms"),
        restore_ms=stats["restore_ms"],
        steps_ms=stats["steps_ms"],
        inference_ms=stats["inference_ms"],
    )


def trace_tree(root):
    rows = []
    for e in sorted(root.edges.values(), key=lambda e: -e.n)[:8]:
        outcomes = []
        for ch in sorted(e.outcomes.values(), key=lambda ch: -ch.n)[:5]:
            next_actions = []
            if ch.child:
                next_actions = [
                    [a.action, a.n, round(a.q, 4)]
                    for a in sorted(ch.child.edges.values(), key=lambda a: -a.n)[:5]
                    if a.n
                ]
            outcomes.append(dict(token=ch.token, count=ch.n, next_actions=next_actions))
        rows.append(dict(action=e.action, visits=e.n, outcomes=outcomes))
    return rows


def search(
    env,
    p,
    opt,
    search_seed,
    *,
    offset=0,
    deadline=None,
    infer=None,
    trace=False,
    stop=None,
    transition=step,
    estimate=leaf,
    discount=1.0,
    bootstrap_truncation=False,
):
    start = time.perf_counter()
    if not 0 < discount <= 1:
        raise ValueError("search discount")
    if (
        (env.decision_active() and not env.is_classic)
        or env.is_finished()
        or not env.can_drop()
    ):
        raise ValueError("not a legal decision")
    before = env.state_hash()
    public = validate_observation(env.observe(), p)
    if not np.array_equal(public["action_mask"], env.legal_actions()):
        raise ValueError("mask mismatch")
    t = time.perf_counter()
    snapshot = env.snapshot(opt.mode)
    branch = env.clone(opt.mode)
    snapshot_ms = (time.perf_counter() - t) * 1000
    stats = dict(
        nodes=0,
        ticks=0,
        depth=0,
        completed=0,
        invalid=0,
        steps_ms=0.0,
        inference_ms=0.0,
        restore_ms=0.0,
        estimated_bytes=0,
        snapshot_ms=snapshot_ms,
    )
    if (opt.prior or opt.value) and not infer:
        raise ValueError("model required")

    def predict(ob):
        t = time.perf_counter()
        prior, value = infer(ob, deadline)
        stats["inference_ms"] += 1000 * (time.perf_counter() - t)
        return prior, value

    def node(ob, world):
        actions = (
            np.flatnonzero(ob["action_mask"]).tolist()
            if opt.width is None
            else candidates(world, ob, p, opt.width)
        )
        if not actions:
            raise ValueError("invalid empty node")
        if opt.prior:
            pr, _ = predict(ob)
            weights = np.asarray(pr, dtype=np.float64)[actions]
            if not np.isfinite(weights).all() or min(weights) < 0 or weights.sum() <= 0:
                raise ValueError("illegal prior")
            weights = weights / weights.sum()
            # Warm-start each candidate once in prior order. Even very large
            # value estimates cannot suppress all unvisited actions.
            order = np.argsort(-weights, kind="stable")
            actions = [actions[i] for i in order]
            weights = weights[order]
        else:
            # Independent permutations avoid a persistent left-edge bias on budgets < A.
            rng = np.random.default_rng(
                seed_for("order", search_seed, offset, stats["nodes"])
            )
            rng.shuffle(actions)
            weights = [1.0 / len(actions)] * len(actions)
        stats["nodes"] += 1
        stats["estimated_bytes"] += 1024 + len(actions) * 160
        return Decision(actions, dict(zip(actions, map(float, weights), strict=True)))

    def interrupted():
        return (deadline is not None and time.monotonic() >= deadline) or (
            stop is not None and stop()
        )

    root = node(public, env)
    for local in range(opt.simulations):
        sim = local + offset
        if (
            interrupted()
            or stats["ticks"] >= opt.tick_limit
            or stats["nodes"] >= opt.node_limit
            or stats["estimated_bytes"] + p.actions * 160 + 2048 > opt.bytes_limit
        ):
            break
        t = time.perf_counter()
        if local:
            branch.restore(snapshot)
        stats["restore_ms"] += (time.perf_counter() - t) * 1000
        here = root
        path = []
        rollout_left = opt.rollout
        leaf_reward = 0.0
        tail_discount = 1.0
        valid = True
        ob = public
        done = False
        for depth in range(opt.horizon):
            if interrupted() or stats["ticks"] >= opt.tick_limit:
                valid = False
                break
            if here is None:
                if not rollout_left:
                    break
                a = candidates(branch, ob, p, 1)[0]
                rollout_left -= 1
            else:
                e = here.select(opt)
                a = e.action
            index = (
                path[0][1].n
                if opt.common_random and path
                else (e.n if opt.common_random else sim)
            )
            branch.reseed_future(seed_for("chance", search_seed, index, depth))
            t = time.perf_counter()
            try:
                ob, r, term, trunc, info = transition(branch, a)
            except InvalidPhysics:
                stats["invalid"] += 1
                valid = False
                break
            stats["steps_ms"] += (time.perf_counter() - t) * 1000
            stats["ticks"] += info["physics_ticks"]
            stats["depth"] = max(stats["depth"], depth + 1)
            done = term or trunc
            if here is not None:
                # Only this parent/action can reach this chance fork. Drop physics
                # is deterministic given this history and the already visible queue.
                token = int(ob["global"][p.S : p.S * 2].argmax())
                if token not in e.outcomes:
                    e.outcomes[token] = Chance(token)
                    stats["estimated_bytes"] += 720
                ch = e.outcomes[token]
                path.append((here, e, ch, r))
                here = ch.child
                if (
                    not done
                    and here is None
                    and depth + 1 < opt.horizon
                    and stats["nodes"] < opt.node_limit
                    and stats["estimated_bytes"] + p.actions * 160 + 2048
                    <= opt.bytes_limit
                ):
                    ch.child = node(ob, branch)
            else:
                leaf_reward += tail_discount * r
                tail_discount *= discount
            if done:
                break
        if not valid or not path:
            continue
        if not done or (bootstrap_truncation and trunc and not term):
            if opt.value:
                leaf_reward += tail_discount * predict(ob)[1]
            elif opt.heuristic:
                leaf_reward += tail_discount * estimate(ob, p)
        if interrupted() or stats["ticks"] > opt.tick_limit:
            break
        backup(path, leaf_reward, discount)
        stats["completed"] += 1
    if before != env.state_hash() or not same(public, env.observe()):
        raise AssertionError("search mutated true world")
    if trace:
        stats["tree"] = trace_tree(root)
    stats["latency_ms"] = 1000 * (time.perf_counter() - start)
    return summarize(root, p.actions) | stats
