"""Choose fixed-tick clips, then replay standard decisions with the camera paused."""

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from ..adapters.display import profile_from_env
from ..adapters.simulator import SimulatorAdapter


def simulator(settings):
    # Deliberately optional on training / evaluation hosts.
    from merge_sim import Simulator

    path = Path(settings["simulator"])
    env = Simulator(str(path))
    config = json.loads(path.read_bytes())
    profile = profile_from_env(env, config, settings["layout"])
    return env, profile


def episode_seed(dataset_seed, index):
    key = f"merge-observer-v1:{dataset_seed}:{index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


def capture_policy(seed, *, mixed=False):
    # Assign the entire episode before any states or scores are observed.
    # All three older policies retain coverage in the mixed web collection.
    if mixed and seed % 9 >= 3:
        return "actor"
    return ("random", "heuristic", "greedy")[seed % 3]


def action(env, policy, rng, p):
    if policy == "random":
        return rng.randrange(p.action_bins)
    # Two geometric policies. Height heuristic balances the surface. Greedy
    # prioritizes immediate same-type contacts. Neither looks at the next token.
    state = env.frame_state()
    kind = state["current_token"]
    radius = p.radii[kind]

    def value(a):
        x = env.action_position(a)
        top, match = radius, False
        for o in state["objects"]:
            gap = (radius + p.radii[o["type"]]) ** 2 - (o["x"] - x) ** 2
            if gap <= 0:
                continue
            y = o["y"] + math.sqrt(gap)
            if y > top:
                top, match = y, o["type"] == kind
        return (match if policy == "greedy" else False, -top + rng.random() * 0.15)

    return max(range(0, p.action_bins, 3), key=value)


@dataclass
class Plan:
    actions: list
    boundaries: list
    merges: list
    terminal: bool
    final_hash: str


def rollout(env, p, seed, policy, max_turns=80):
    rng = random.Random(seed)
    env.reset(seed)
    actions, boundaries, merges = [], [], []
    for _ in range(max_turns):
        a = action(env, policy, rng, p)
        info = env.step(a)[-1]
        if info["error"]:
            raise RuntimeError(
                f"invalid simulator trajectory: {info['termination_reason']}"
            )
        actions.append(a)
        boundaries.append(info["total_physics_ticks"])
        merges.extend(event["tick"] for event in info["merge_events"])
        if env.is_finished():
            break
    return Plan(actions, boundaries, merges, env.is_finished(), env.state_hash())


def clips(plan, count, stride, seed):
    """Disjoint bursts, each with three context frames. End a burst exactly
    at ready or terminal states, even when the tick is odd. No invented frames.
    """
    if not 1 <= count <= 100 or stride < 1:
        raise ValueError("unbounded episode request")
    rng = random.Random(seed ^ 0x59D4)
    last = plan.boundaries[-1]
    groups = min(count, max(1, math.ceil(count / 5)))
    while groups > 1 and (count + 3 * groups) * stride > last + 1:
        groups -= 1
    if (count + 3 * groups - 1) * stride > last:
        raise ValueError("trajectory too short for requested clip")
    # Non-intersecting time strata keep adjacent clips from crossing.
    output = []
    for i in range(groups):
        n = count // groups + int(i < count % groups)
        lo = i * (last + 1) // groups
        hi = (i + 1) * (last + 1) // groups - 1
        span = (n + 2) * stride
        if lo + span > hi:
            # A very short episode. Use one continuous valid window range.
            return [list(range(0, (count + 3) * stride, stride))]
        boundaries = [t for t in plan.boundaries if lo + span <= t <= hi]
        events = [t for t in plan.merges if lo + span <= t + stride <= hi]
        if i == groups - 1 and plan.terminal:
            end = hi
        elif i == 0 and seed % 5 == 0:
            end = lo + span
        elif i % 3 == 2 and events:
            end = rng.choice(events) + stride
        elif (i == 1 or i == groups - 1 or seed % 3 == 0) and boundaries:
            end = rng.choice(boundaries)
        else:
            end = rng.randint(lo + span, hi)
        output.append(list(range(end - span, end + 1, stride)))
    return output


class SimulatorProvider:
    source = "synthetic"

    def __init__(self, settings):
        self.env, self.profile = simulator(settings)
        self.settings = settings
        self.stride = math.ceil(self.profile.hz / 30)

    def stream(self, index, windows):
        p, env = self.profile, self.env
        seed = episode_seed(self.settings["seed"], index)
        policy = capture_policy(seed)
        plan = rollout(env, p, seed, policy, max_turns=(45, 80, 150)[(seed // 3) % 3])
        schedule = clips(plan, windows, self.stride, seed)
        ticks = [t for burst in schedule for t in burst]
        self.starts = []
        base = 0
        for burst in schedule:
            self.starts.extend(range(base, base + len(burst) - 3))
            base += len(burst)
        self.info = dict(
            episode_id=f"ep{index:07d}",
            seed=seed,
            policy=policy,
            config_hash=p.config_hash,
            frames=len(ticks),
            windows=windows,
            starts=self.starts,
        )
        env.reset(seed)
        adapter = SimulatorAdapter(
            env, p, episode_id=self.info["episode_id"], seed=seed
        )
        self.timings = {"render": 0.0, "gt": 0.0}
        i = 0

        def capture():
            snap = adapter.capture(i)
            if snap.tick != ticks[i]:
                raise ValueError("missed scheduled physics tick")
            for k, v in adapter.timings.items():
                self.timings[k] += v
            # These tags are evaluation strata only and are never model inputs.
            tick = snap.tick
            snap.provenance.update(
                phase=(
                    "early"
                    if tick < plan.boundaries[-1] / 3
                    else "mid"
                    if tick < 2 * plan.boundaries[-1] / 3
                    else "late"
                ),
                near_terminal=plan.terminal and plan.boundaries[-1] - tick <= p.hz,
                pre_merge=any(0 < t - tick <= self.stride for t in plan.merges),
                post_merge=any(0 <= tick - t <= self.stride for t in plan.merges),
            )
            return snap

        if ticks[0] == 0:
            yield capture()
            i += 1
        tick = 0
        for a, boundary in zip(plan.actions, plan.boundaries, strict=True):
            if i == len(ticks) or ticks[i] > boundary:
                env.step(a)
                tick = boundary
            else:
                env.begin_decision(a)
                while env.decision_active():
                    env.tick()
                    tick += 1
                    if i < len(ticks) and tick == ticks[i]:
                        yield capture()
                        i += 1
                if tick != boundary:
                    raise ValueError("decision boundaries diverged")
        if i != len(ticks) or env.state_hash() != plan.final_hash:
            raise RuntimeError("capture changed control trajectory")
