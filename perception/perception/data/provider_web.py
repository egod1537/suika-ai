"""Real local browser observations. Labels and trajectory selection never enter inference."""

import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from ..adapters.simulator import _check_observation, _ui_labels
from ..adapters.web import CLASSIC, LAYOUT
from ..contracts import SIM_SCHEMA, WEB_RENDERER, Label, Profile, Snapshot
from .provider_simulator import Plan, action, capture_policy, clips, episode_seed
from .schemas import digest

HOLD = 16


def configuration(settings, per_episode):
    layout = yaml.safe_load(LAYOUT.read_bytes())
    settings.update(
        provider="web",
        simulator=str(CLASSIC),
        layout=layout,
        windows_per_episode=per_episode,
        lease_seconds=210,
        board_size=[256, 384],
        storage="npz",
    )


def web_profile():
    from merge_sim import Simulator

    d = json.loads(CLASSIC.read_bytes())
    env = Simulator(CLASSIC, debug_events=True)
    layout = yaml.safe_load(LAYOUT.read_bytes())
    info = env.schema()
    if (
        not env.is_classic
        or env.physics_hz != layout["physics_hz"]
        or info["actions"] != layout["action_bins"]
    ):
        raise ValueError("web configuration")
    w, h = layout["viewport"]

    def norm(k):
        return tuple(v / s for v, s in zip(layout[k], (w, h, w, h), strict=True))

    return Profile(
        profile_id=WEB_RENDERER + "-" + digest(LAYOUT)[:12],
        config_hash=env.config_hash,
        viewport=(w, h),
        dpr=layout["dpr"],
        board=norm("board"),
        ui=tuple(norm(k) for k in ("current", "next", "score", "state")),
        hz=env.physics_hz,
        cooldown=0,
        width=d["board_width"],
        height=d["board_height"],
        types=info["token_types"],
        type_ids=tuple(range(info["token_types"])),
        spawnable=info["spawnable_types"],
        radii=tuple(t["radius"] for t in d["tokens"]),
        max_objects=info["max_objects"],
        action_bins=info["actions"],
        policy_version="merge-4",
        velocity_reference=d["velocity_reference"],
    )


def capture_actor(settings, profile):
    """Only the capture worker uses public simulator observations to select scenes."""
    if "actor_sha256" not in settings:
        return None
    import torch

    from planning.policy import (
        distribution,
        load_actor,
        pack,
        tensor_inputs,
    )
    from planning.rollout import spec_for

    torch.set_num_threads(1)
    actor = load_actor(Path(settings["capture_actor"]), settings["actor_sha256"])
    # The policy identifies the exact configuration file. The camera identifies
    # the native configuration with debug events enabled for labelling.
    if (
        not actor.spec.x_bounds
        or profile != web_profile()
        or actor.spec != spec_for(actor.spec.head)
    ):
        raise ValueError("capture actor does not match the web profile")

    @torch.inference_mode()
    def choose(obs):
        batch = pack({k: np.expand_dims(v, 0) for k, v in obs.items()}, observable=True)
        inputs = tensor_inputs(batch)
        probs = distribution(actor(inputs), inputs["action_mask"])[0][0]
        return int(probs.argmax())

    return choose


def trajectory(seed, p, policy, max_turns, actor=None, *, replay=None, births=None):
    """Plan ordinary commands at one physics step per frame and verify browser playback."""
    from merge_sim import Simulator

    env = Simulator(CLASSIC, debug_events=True)
    env.reset(seed)
    rng = random.Random(seed ^ 0xBE47)
    if (policy == "actor") != (actor is not None):
        raise ValueError("invalid capture policy")
    if (replay is not None) != (policy == "training_replay") or (
        replay is not None
        and (
            births is None
            or replay["seed"] != seed
            or len(replay["actions"]) != max_turns
        )
    ):
        raise ValueError("mismatched replay input")
    actions, bounds, merges = [], [], []
    for step in range(max_turns):
        if replay is not None:
            a = replay["actions"][step]
            if (
                type(a) is not int
                or not 0 <= a < 512
                or not env.can_drop()
                or not env.observe()["action_mask"][a]
            ):
                raise ValueError("illegal recorded action")
        else:
            a = (
                actor(env.observe())
                if actor is not None
                else action(env, policy, rng, p)
            )
        actions.append(a)
        env.begin_desktop_decision_at_position(a, env.action_position(a))
        while not (env.can_drop() or env.is_finished()):
            env.tick()
        for _ in range(HOLD):
            if env.is_finished():
                break
            env.tick()
        info = env.last_result()[-1]
        if info["error"]:
            raise ValueError("invalid reference trajectory")
        bounds.append(info["total_physics_ticks"])
        merges.extend(item["tick"] for item in info["merge_events"])
        if replay is not None:
            for item in info["merge_events"]:
                if item["result_type"] in (p.types - 2, p.types - 1):
                    births.setdefault(item["result_type"], item["tick"])
        if env.is_finished():
            break
    if replay is not None and (
        not env.is_finished()
        or actions != replay["actions"]
        or env.score != replay["score"]
        or len(births) != 2
    ):
        raise ValueError("training game did not reproduce")
    return Plan(actions, bounds, merges, env.is_finished(), env.state_hash())


def visible_body(o, frame, p):
    # Classic's first merge frame still displays the outgoing pair. Do not
    # train a center there for a new body whose sprite is not visible yet.
    gone = any(
        row["result"] == o["id"] and row["tick"] == frame["total_ticks"]
        for row in frame["eliminating"]
    )
    x, y = o["x"], o["y"]
    r = p.radii[o["type"]]
    fraction = (
        0.0
        if gone
        else max(0.0, min(1.0, 0.5 + min(x, y, p.width - x, p.height - y) / (2 * r)))
    )
    return Label(
        o["id"],
        o["type"],
        x,
        y,
        r,
        o["vx"],
        o["vy"],
        visible_fraction=fraction,
        regression_valid=fraction >= 0.5 and 0 <= x < p.width and 0 < y <= p.height,
    )


def decision_clips(plan, count, stride):
    """Four real frames before uniformly spaced commands, including the last ready state."""
    ends = plan.boundaries[:-1] if plan.terminal else plan.boundaries
    if count < 1 or len(ends) < count or stride != 2:
        raise ValueError("insufficient decision positions")
    indices = np.rint(np.linspace(0, len(ends) - 1, count)).astype(int)
    groups = [list(range(ends[i] - 3 * stride, ends[i] + 1, stride)) for i in indices]
    if groups[0][0] < 0 or any(a[-1] >= b[0] for a, b in zip(groups, groups[1:])):
        raise ValueError("overlapping decision clips")
    return groups


class WebProvider:
    def __init__(self, settings, view):
        self.profile = web_profile()
        self.settings = settings
        self.view = view
        self.actor = capture_actor(settings, self.profile)
        self.stride = settings["layout"]["stride"]

    def snap(self, i, plan):
        p, env = self.profile, self.view.env
        t = perf_counter()
        before = env.state_hash()
        frame = env.frame_state()
        tick = frame["total_ticks"]
        _check_observation(frame, env.observe(), p)
        shown = self.view.page.evaluate("classic.display()")
        ui = _ui_labels(frame, p)
        # At landing the next panel can STILL show the old next fruit. The
        # newly drawn random fruit must not be used as its label in that frame.
        ui["next_type"] = shown["next"]
        ui["valid"]["next_type"] = shown["next"] is not None
        ui["drop_x"] = shown["x"] / p.width
        if bool(shown["preview"]) != ui["can_drop"]:
            raise ValueError("preview visibility")
        self.timings["gt"] += perf_counter() - t
        t = perf_counter()
        raw = np.ascontiguousarray(self.view.rgb())
        self.timings["render"] += perf_counter() - t
        if env.state_hash() != before or env.config_hash != p.config_hash:
            raise ValueError("mismatched web state")
        last = plan.boundaries[-1]
        meta = dict(
            turn=frame["turn"],
            merge_count=frame["merge_count"],
            phase="early"
            if tick < last / 3
            else "mid"
            if tick < last * 2 / 3
            else "late",
            near_terminal=plan.terminal and last - tick <= p.hz,
            pre_merge=any(0 < m - tick <= self.stride for m in plan.merges),
            post_merge=any(0 <= tick - m <= self.stride for m in plan.merges),
        )
        s = Snapshot(
            raw,
            tick,
            tick,
            tick / p.hz,
            self.info["episode_id"],
            self.info["seed"],
            p.profile_id,
            p.config_hash,
            WEB_RENDERER,
            p.image_to_world(),
            [visible_body(o, frame, p) for o in frame["objects"]],
            ui,
            meta,
            i,
            SIM_SCHEMA,
        )
        s.validate(p)
        return s

    def stream(self, index, windows):
        p, v = self.profile, self.view
        seed = episode_seed(self.settings["seed"], index)
        policy = capture_policy(seed, mixed=self.actor is not None)
        if "replays" in self.settings:
            from .rare import clips as replay_clips

            policy = "training_replay"
            replay = self.settings["replays"][index]
            seed = replay["seed"]
            births = {}
            plan = trajectory(
                seed, p, policy, len(replay["actions"]), replay=replay, births=births
            )
        elif policy == "actor":
            plan = trajectory(seed, p, policy, 360, self.actor)
        else:
            # Keep the historical turn distribution for baseline-only data.
            divisor = 9 if self.actor is not None else 3
            plan = trajectory(seed, p, policy, (42, 86, 154)[(seed // divisor) % 3])
        decisions = (
            self.settings.get("decision_only", False) or policy == "training_replay"
        )
        schedule = (
            replay_clips(
                plan, [births[p.types - 2], births[p.types - 1]], windows, self.stride
            )
            if policy == "training_replay"
            else decision_clips(plan, windows, self.stride)
            if decisions
            else clips(plan, windows, self.stride, seed)
        )
        ticks = []
        starts = []
        for burst in schedule:
            starts.extend(range(len(ticks), len(ticks) + len(burst) - 3))
            ticks.extend(burst)
        self.info = dict(
            episode_id=f"ep{index:07d}",
            seed=seed,
            policy=policy,
            config_hash=p.config_hash,
            frames=len(ticks),
            windows=windows,
            starts=starts,
        )
        self.timings = {"render": 0.0, "gt": 0.0, "commands": 0.0}
        v.reset(seed)
        i = now = 0
        if ticks[0] == 0:
            yield self.snap(i, plan)
            i += 1
        for a, stop in zip(plan.actions, plan.boundaries, strict=True):
            t = perf_counter()
            v.aim(v.env.action_position(a))
            v.drop()
            if v.session.action != a:
                raise ValueError("incorrect input")
            v.aim(p.width / 2)
            self.timings["commands"] += perf_counter() - t
            while i < len(ticks) and ticks[i] <= stop:
                t = perf_counter()
                v.advance(ticks[i] - now)
                self.timings["commands"] += perf_counter() - t
                now = ticks[i]
                s = self.snap(i, plan)
                if s.tick != now:
                    raise ValueError("missed capture tick")
                if (
                    decisions
                    and i % 4 == 3
                    and (now != stop or not v.env.can_drop() or v.env.is_finished())
                ):
                    raise ValueError("not a live release boundary")
                i += 1
                yield s
            if now < stop:
                t = perf_counter()
                v.advance(stop - now)
                self.timings["commands"] += perf_counter() - t
                now = stop
        if i != len(ticks) or v.env.state_hash() != plan.final_hash:
            raise ValueError("browser commands and reference trajectory diverged")
