"""Reachable starts from approved training trajectories. No validation game is sampled."""

import json
from collections import Counter

import numpy as np

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json

from .cycles import is_double, world_objects
from .state import seed_for


class AdaptiveStarts:
    """Choose only the next reset distribution from recent completed ordinary games."""

    def __init__(self, config, full, has_mid):
        self.cfg = config
        middle = config["mid_mix"] if has_mid else [1.0, 0.0, 0.0]
        self.mixtures = [[1.0, 0.0, 0.0], list(middle), list(full)]
        self.window = []
        self.total = 0
        self.history = []

    @property
    def level(self):
        return self.history[-1]["level"] if self.history else 0

    @property
    def mixture(self):
        return self.mixtures[self.level]

    def observe(self, ended, version):
        c = self.cfg
        for _, turns, _ in ended:
            self.window.append(int(turns))
            self.window = self.window[-c["window"] :]
            self.total += 1
            if (
                len(self.window) < c["window"]
                or (self.total - c["window"]) % c["every"]
            ):
                continue
            mid = sum(t >= c["mid_drops"] for t in self.window) / len(self.window)
            late = sum(t >= c["late_drops"] for t in self.window) / len(self.window)
            level = 0 if mid < c["mid_rate"] else 1 + int(late >= c["late_rate"])
            self.history.append(
                dict(
                    level=level,
                    policy_version=int(version),
                    ordinary_games=self.total,
                    mid=mid,
                    late=late,
                    mixture=self.mixtures[level].copy(),
                )
            )

    def state(self):
        return dict(
            window=self.window.copy(), total=self.total, history=self.history.copy()
        )

    def restore(self, data):
        n = data["total"]
        w = self.cfg["window"]
        steps = range(w, n + 1, self.cfg["every"])
        if (
            type(n) is not int
            or n < 0
            or len(data["window"]) != min(n, w)
            or any(type(t) is not int or t < 1 for t in data["window"])
            or len(steps) != len(data["history"])
            or any(
                x["ordinary_games"] != i
                or x["level"] not in (0, 1, 2)
                or x["mixture"] != self.mixtures[x["level"]]
                for i, x in zip(steps, data["history"], strict=True)
            )
        ):
            raise ValueError("incompatible curriculum progress")
        self.window = data["window"].copy()
        self.total = n
        self.history = data["history"].copy()


class Curriculum:
    def __init__(self, study, spec, source, run_seed, p):
        from merge_sim import Simulator

        from .rollout import spec_for

        self.study = study
        self.seed = run_seed
        self.items = []
        self.groups = {"mid": [], "late": []}
        self.active = [None] * study["ppo"]["envs"]
        self.counts = Counter()
        data = json.loads(source.read_bytes())
        adaptive = study["model"]["curriculum"] == "C2"
        if adaptive:
            pin = study["experiment"]["adaptive"]
            if data["job"] != pin["training"] or digest(source) != pin["source"]:
                raise ValueError("wrong adaptive curriculum source")
        original = spec_for("surface")
        frozen = data["identity"]
        if (
            data.get("format") != "ppo-training-games-v1"
            or data["source"] != "on-policy"
            or data["action_mode"] != "sample"
            or frozen["seed"] not in study["seeds"]["train"]
            or frozen["spec"]["config_hash"] != original.config_hash
            or frozen["spec"]["version"] != original.version
            or frozen["spec"]["actions"] != 512
            or frozen["spec"]["hold_ticks"] != 16
            or spec != original
        ):
            raise ValueError("training-only fixed-drop source required")
        self.source = data["job"]
        seen = set()
        for record in data["games"].values():
            r = record.copy()
            h = r.pop("sha256")
            if h != digest_obj(r):
                raise ValueError("training trace hash mismatch")
            if h in seen:
                continue
            seen.add(h)
            env = Simulator(CLASSIC)
            env.reset(r["seed"])
            late = 0
            for i, a in enumerate(r["actions"], 1):
                ob, _, term, trunc, info = env.step_classic_interval(
                    drop_bin=a, hold_ticks=spec.hold_ticks
                )
                if info["error"] or trunc or term != (i == len(r["actions"])):
                    raise ValueError("training trajectory divergence")
                if term:
                    break
                items = world_objects(ob, p)[:, 2]
                high = int((items == p.K - 1).sum())
                post = any(is_double(m, p) for m in info["merge_events"])
                if post:
                    group = "post"
                elif high and (
                    not late or (i - late) >= study["model"]["late_interval"]
                ):
                    group = "near" if high >= 2 else "watermelon"
                    late = i
                elif not high and i in study["model"]["mid_turns"]:
                    group = "mid"
                else:
                    continue
                self.groups["mid" if group == "mid" else "late"].append(len(self.items))
                self.items.append(
                    dict(
                        kind=group,
                        source_hash=h,
                        hash=env.state_hash(),
                        snapshot=env.snapshot(),
                        seed=r["seed"],
                        history=r["actions"][:i],
                        score=info["score"],
                        turn=i,
                        tick=info["total_physics_ticks"],
                    )
                )
            if info["score"] != r["score"]:
                raise ValueError("source score mismatch")
        if not self.items:
            raise ValueError("empty curriculum pool")
        weights = np.asarray(study["model"]["mixture"], float)
        if (
            weights.shape != (3,)
            or min(weights) < 0
            or not np.isclose(weights.sum(), 1.0)
        ):
            raise ValueError("mixture")
        for j, k in enumerate(("mid", "late"), 1):
            if not self.groups[k]:
                weights[0] += weights[j]
                weights[j] = 0
        self.full = weights.tolist()
        self.adaptive = (
            AdaptiveStarts(pin, self.full, bool(self.groups["mid"]))
            if adaptive
            else None
        )

    @property
    def mixture(self):
        return self.adaptive.mixture if self.adaptive else self.full

    def observe(self, ended, version):
        if self.adaptive:
            self.adaptive.observe(ended, version)

    def state(self):
        state = dict(active=self.active.copy(), counts=dict(self.counts))
        if self.adaptive:
            state["adaptive"] = self.adaptive.state()
        return state

    def restore(self, state):
        if self.adaptive:
            self.adaptive.restore(state["adaptive"])
        self.active = state["active"].copy()
        self.counts = Counter(state["counts"])

    def prefix(self, i):
        key = self.active[i]
        return self.items[key] if key is not None else None

    def reset(self, w, slots):
        if not slots:
            return
        sel = []
        plain = []
        for i in slots:
            rng = np.random.default_rng(
                seed_for("curriculum", self.seed, i, w.episodes[i])
            )
            group = rng.choice(["empty", "mid", "late"], p=self.mixture)
            if group == "empty":
                self.active[i] = None
                self.counts["empty"] += 1
                plain.append(i)
                continue
            idx = int(rng.choice(self.groups[group]))
            self.active[i] = idx
            self.counts[self.items[idx]["kind"]] += 1
            sel.append(i)
        if plain:
            seeds = [
                (
                    seed_for("ppo-environment", self.seed, i)
                    + w.episodes[i] * 0x9E3779B97F4A7C15
                )
                & ((1 << 64) - 1)
                for i in plain
            ]
            obs, _ = w.env.reset_at(plain, seeds)
            for k, v in obs.items():
                w.obs[k][plain] = v
            for i, seed in zip(plain, seeds, strict=True):
                w.seeds[i] = seed
        if not sel:
            return
        obs, info = w.env.restore_at(sel, [self.prefix(i)["snapshot"] for i in sel])
        hashes = w.env.state_hashes()
        for k, v in obs.items():
            w.obs[k][sel] = v
        for i, entry in zip(sel, info, strict=True):
            item = self.prefix(i)
            if (
                hashes[i] != item["hash"]
                or entry["score"] != item["score"]
                or entry["turn"] != item["turn"]
            ):
                raise ValueError("restored trajectory mismatch")
            w.seeds[i] = item["seed"]
            w.scores[i] = item["score"]
            acc = w.accounting
            acc.ticks[i] = item["tick"]
            acc.drops[i] = item["turn"]
            log = acc.logs[i]
            log.score = item["score"]
            log.start = (item["tick"], item["turn"], 0, item["score"])

    def export(self, c):
        write_json(
            c.path / "curriculum.json",
            dict(
                source=self.source,
                adaptive=self.adaptive.state() if self.adaptive else None,
                mixture=self.mixture,
                counts=dict(self.counts),
                items=[
                    {k: v for k, v in x.items() if k != "snapshot"} for x in self.items
                ],
            ),
        )
        c.output("curriculum", "curriculum.json")
