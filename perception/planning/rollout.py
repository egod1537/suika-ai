"""Bounded vector rollout. The simulator remains on the collection side."""

import json
import time
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from .highlights import TrainingGames
from .learning import gae, normalize
from .policy import (
    WEB_FEATURES,
    WEB_VERSION,
    PolicySpec,
    distribution,
    pack,
    tensor_inputs,
)
from .state import CONFIG, Profile, environment, seed_for


def environment_for(head):
    if head in WEB_FEATURES:
        from merge_sim import Simulator

        from perception.adapters.web import CLASSIC

        env = Simulator(CLASSIC)
        return env, Profile.of(env, CLASSIC, classic=True)
    env = environment()
    return env, Profile.of(env)


def spec_for(head="flat"):
    env, p = environment_for(head)
    kw = {}
    if head in WEB_FEATURES:
        from perception.data.provider_web import CLASSIC, HOLD, web_profile

        api = web_profile()
        kw = dict(
            version=WEB_VERSION,
            hold_ticks=HOLD,
            x_bounds=(env.action_position(0), env.action_position(p.actions - 1)),
        )
        identity = api.profile_id
        d = json.loads(CLASSIC.read_bytes())
    else:
        identity = "instrument-1-" + env.config_hash
        d = json.loads(CONFIG.read_bytes())
    spec = PolicySpec(
        identity,
        p.config_hash,
        p.actions,
        p.K,
        p.S,
        p.cap,
        p.width,
        p.height,
        p.velocity,
        p.radii,
        d["drop_epsilon"],
        p.hz,
        head=head,
        **kw,
    )
    for i in range(5 if kw else 64):
        o, _ = env.reset(i)
        kind = int(o["global"][: p.S].argmax())
        for a in range(p.actions):
            if abs(spec.x(kind, a) - env.action_position(a)) > 2e-6:
                raise ValueError("unverified action decoder")
    return spec


def compatible_head(spec):
    """Validate the unchanged drop coordinates in the training/evaluation process."""
    from dataclasses import replace

    if hasattr(spec, "original"):
        expected = spec_for("surface")
        if spec.original() != replace(expected, hidden=spec.hidden):
            raise ValueError("study environment mismatch")
        return "surface"
    if spec != spec_for(spec.head):
        raise ValueError("model and profile mismatch")
    return spec.head


class Worlds:
    """C++ BatchSimulator with exact public-history replay at optimizer boundaries."""

    def __init__(
        self, count, workers, seed, previous=None, *, spec=None, study=None, starts=None
    ):
        from merge_sim import BatchSimulator

        self.count = count
        self.spec = spec
        self.web = bool(spec and spec.x_bounds)
        self.study = study
        self.accounting = None
        config = CONFIG
        if study:
            from experiment_runtime.studies import CLASSIC

            from .study_rollout import Accounting

            self.accounting = Accounting(self, study)
            config = CLASSIC
        elif self.web:
            from perception.adapters.web import CLASSIC

            config = CLASSIC
        self.env = BatchSimulator(count, str(config), workers=workers, auto_reset=True)
        self.seeds = [seed_for("ppo-environment", seed, i) for i in range(count)]
        self.history = [[] for _ in range(count)]
        self.scores = [0] * count
        self.episodes = [0] * count
        self.games = TrainingGames() if self.web else None
        self.reached_top = [False] * count
        self.obs, _ = self.env.reset(self.seeds)
        self.curriculum = None
        if starts is not None:
            from .curriculum import Curriculum

            self.curriculum = Curriculum(
                study, spec, starts, seed, self.accounting.profile
            )
        if previous:
            self.restore(previous)
        elif self.curriculum:
            self.curriculum.reset(self, list(range(self.count)))

    def step(self, actions, replay=False):
        if self.accounting:
            return self.accounting.step(self, actions, replay)
        if self.web:
            return self.env.step_classic(actions, self.spec.hold_ticks)
        return self.env.step(actions)

    def state(self):
        return dict(
            seeds=self.seeds.copy(),
            history=deepcopy(self.history),
            scores=self.scores.copy(),
            episodes=self.episodes.copy(),
            reached_top=self.reached_top.copy(),
            games=self.games.state() if self.web else None,
            hashes=self.env.state_hashes(),
            **(dict(curriculum=self.curriculum.state()) if self.curriculum else {}),
            **(dict(intervals=self.accounting.state()) if self.accounting else {}),
        )

    def restore(self, state):
        # Restore all slots at the same right edge. Earlier dummy steps are
        # discarded by reset_at before replay begins for each shorter history.
        if len(state["history"]) != self.count:
            raise ValueError("slot count")
        histories = state["history"]
        if self.curriculum:
            self.curriculum.restore(state["curriculum"])
            histories = [
                (self.curriculum.prefix(i) or {}).get("history", []) + h
                for i, h in enumerate(histories)
            ]
        length = max(map(len, histories))
        for t in range(length + 1):
            reset = [i for i, h in enumerate(histories) if len(h) == length - t]
            if reset:
                values, _ = self.env.reset_at(reset, [state["seeds"][i] for i in reset])
                for k, v in values.items():
                    self.obs[k][reset] = v
            if t < length:
                a = [h[t - length] if len(h) >= length - t else 0 for h in histories]
                self.obs, *_ = self.step(a, replay=True)
        if self.env.state_hashes() != state["hashes"]:
            raise ValueError("inexact environment resume")
        self.seeds, self.history, self.scores, self.episodes = (
            deepcopy(state[k]) for k in ("seeds", "history", "scores", "episodes")
        )
        if len(state["reached_top"]) != self.count or any(
            type(x) is not bool for x in state["reached_top"]
        ):
            raise ValueError("invalid tier history")
        self.reached_top = state["reached_top"].copy()
        if self.web:
            self.games.restore(state["games"])

        if self.accounting:
            self.accounting.restore(state["intervals"])

    def advance(self, actions, *, version=0, values=None):
        if (
            not self.accounting
            and not self.obs["action_mask"][np.arange(self.count), actions].all()
        ):
            raise ValueError("illegal command")
        ob, r, term, trunc, details = self.step(actions.tolist())
        if self.accounting:
            self.accounting.apply(
                self, actions, ob, r, term, trunc, details, version, values
            )
        if self.web:
            self.games.turn += 1
        valid = np.array([not x["error"] for x in details], bool)
        ended = []
        for i, info in enumerate(details):
            if valid[i] and int(r[i]) != int(info["score"]) - self.scores[i]:
                raise ValueError("reward is not a score delta")
            self.history[i].append(int(actions[i]))
            self.scores[i] = int(info["score"])
            # Outcome accounting only. The actor never receives these events.
            if self.web and not self.reached_top[i]:
                self.reached_top[i] = any(
                    m["result_type"] == self.spec.types - 1
                    for m in info["merge_events"]
                )
            if term[i] or trunc[i]:
                if (
                    "final_observation" not in info
                    or info["final_observation"]["action_mask"].any()
                ):
                    raise ValueError("final state missing")
                if (
                    term[i]
                    and valid[i]
                    and not (self.curriculum and self.curriculum.prefix(i))
                ):
                    ended.append((self.scores[i], info["turn"], self.reached_top[i]))
                    if self.web:
                        self.games.finish(
                            i,
                            self.episodes[i],
                            self.seeds[i],
                            self.history[i],
                            self.scores[i],
                            self.reached_top[i],
                        )
                self.reached_top[i] = False
                self.seeds[i] = int(info["reset_seed"])
                self.episodes[i] += 1
                self.scores[i] = 0
                self.history[i] = []
        self.obs = ob
        if self.curriculum:
            # Exclude restored starts and time limits from the mastery window.
            self.curriculum.observe(ended, version)
            self.curriculum.reset(self, np.flatnonzero(term | trunc).tolist())
        return r.astype(np.float32), term, trunc, valid, details, ended


@dataclass
class Rollout:
    inputs: dict
    samples: dict
    version: int
    raw: dict
    finals: dict
    metrics: dict
    queries: torch.Tensor | None = None


def collect(
    worlds, net, horizon, version, cfg, *, progress=lambda *_: None, perturb=None
):
    start = time.perf_counter()
    net.eval()
    e = worlds.count
    T = horizon
    raw = {
        k: np.zeros((T, e), dtype=d)
        for k, d in (
            ("reward", np.float32),
            ("actions", np.int64),
            ("old_logp", np.float32),
            ("old_value", np.float32),
            ("terminated", bool),
            ("truncated", bool),
            ("valid", bool),
            ("episode_id", np.int64),
            ("ticks", np.int32),
            ("policy_version", np.int64),
        )
    }
    accounting = getattr(worlds, "accounting", None)
    if accounting:
        for k, d in (
            ("raw_score", np.int32),
            ("discounted_score", np.float32),
            ("bonus", np.float32),
            ("potential", np.float32),
            ("duration", np.float32),
            ("removals", np.int32),
            ("cycle_id", np.int32),
            ("drop_index", np.int32),
            ("decision_index", np.int32),
            ("is_drop", bool),
        ):
            raw[k] = np.zeros((T, e), d)
    raw["policy_version"].fill(version)
    inputs = {}
    finals = {}
    final_labels = {}
    scores = []
    lengths = []
    top_games = 0
    inference = physics = 0.0
    queries = None
    if cfg.get("cache_spatial"):
        if not net.spec.x_bounds or e * T > 2048:
            raise ValueError("unsupported spatial cache")
        # Allocate outside inference_mode. The learner backpropagates through
        # the spatial projection, never through the observation geometry.
        queries = torch.empty((T * e, net.points.shape[-1], net.spatial.in_features))
    # The published CPU actor is immutable until every slot's rollout has sealed.
    with torch.inference_mode():
        for t in range(T):
            progress("collect", t, T)
            b = pack(worlds.obs, observable=cfg.get("observable", False))
            if perturb:
                b = perturb(b)
            if accounting:
                b = accounting.inputs(b, net.spec)
            if not inputs:
                inputs = {
                    k: np.empty((T,) + v.shape, dtype=v.dtype) for k, v in b.items()
                }
            for k, v in b.items():
                inputs[k][t] = v
            now = time.perf_counter()
            x = tensor_inputs(b)
            if queries is None:
                logits, value = net(x)
            else:
                local = net.surface_features(x)
                queries[t * e : (t + 1) * e].copy_(local)
                logits, value = net(x, queries=local)
            prob, lp, _ = distribution(logits, x["action_mask"])
            acts = torch.multinomial(prob, 1)
            raw["actions"][t] = acts[:, 0].numpy()
            raw["old_logp"][t] = lp.gather(-1, acts)[:, 0].numpy()
            raw["old_value"][t] = value.numpy()
            raw["episode_id"][t] = np.asarray(worlds.episodes) * e + np.arange(e)
            inference += time.perf_counter() - now
            now = time.perf_counter()
            kwargs = (
                dict(version=version, values=raw["old_value"][t]) if accounting else {}
            )
            reward, term, trunc, valid, info, ended = worlds.advance(
                raw["actions"][t], **kwargs
            )
            physics += time.perf_counter() - now
            raw["reward"][t] = reward
            raw["terminated"][t] = term
            raw["truncated"][t] = trunc
            raw["valid"][t] = valid
            raw["ticks"][t] = [v["physics_ticks"] for v in info]
            if accounting:
                for i, item in enumerate(info):
                    for k, v in item["learning"].items():
                        raw[k][t, i] = v
                    raw["drop_index"][t, i] = item["turn"]
                    for k in ("decision_index", "cycle_id", "is_drop"):
                        raw[k][t, i] = item[k]
            for i in np.flatnonzero(term | trunc):
                finals[(t, int(i))] = info[i]["final_observation"]
                if accounting and accounting.measure and trunc[i]:
                    final_labels[t, int(i)] = [info[i].get("training_motion", [])]
            for score, length, reached_top in ended:
                top_games += int(reached_top)
                scores.append(score)
                lengths.append(length)
            if accounting and accounting.study["ppo"]["cycle_aware"]:
                rule = accounting.study["ppo"]
                used = t + 1
                if (
                    used >= rule["horizon"] - rule["cycle_tail"]
                    and used % rule["interval_recheck"] == 0
                    and used < horizon
                ):
                    k = max(0, used - rule["interval_recheck"])
                    # Both outcomes are eligible. Never discard intervening partial games.
                    if (
                        raw["terminated"][k:used]
                        | raw["truncated"][k:used]
                        | (raw["removals"][k:used] > 0)
                    ).any():
                        T = used
                        raw = {k: v[:T] for k, v in raw.items()}
                        inputs = {k: v[:T] for k, v in inputs.items()}
                        if queries is not None:
                            queries = queries[: T * e]
                        break
        # Value bootstraps below are not action decisions. Only count sensor
        # errors applied to observations the policy actually played from.
        sensor = perturb.counts.copy() if cfg.get("noise_profile") else {}
        end_input = pack(worlds.obs, observable=cfg.get("observable", False))
        if perturb:
            end_input = perturb(end_input)
        if accounting:
            end_input = accounting.inputs(end_input, net.spec)
        _, boundary = net(tensor_inputs(end_input))
        following = np.roll(raw["old_value"], -1, axis=0)
        following[-1] = boundary.numpy()
        # Never read the value of the reset observation as a time-limit bootstrap.
        for (t, i), final in finals.items():
            if (
                raw["truncated"][t, i]
                and raw["valid"][t, i]
                and cfg.get("time_limit_bootstrap", True)
            ):
                v = {k: np.expand_dims(a, 0) for k, a in final.items()}
                final_input = pack(v, observable=cfg.get("observable", False))
                if perturb:
                    final_input = perturb(final_input)
                if accounting:
                    final_input = accounting.inputs(
                        final_input,
                        net.spec,
                        final=True,
                        labels=final_labels.get((t, i)),
                    )
                _, last = net(tensor_inputs(final_input))
                following[t, i] = last.item()
            else:
                following[t, i] = 0
    if not np.all(raw["policy_version"] == version):
        raise ValueError("mixed rollout")
    if not raw["valid"].any():
        raise RuntimeError("no physical transitions")
    spatial = {}
    if accounting and "spatial" in accounting.study:
        from .spatial.reward import shape_rollout

        spatial = shape_rollout(raw, inputs, end_input, finals, accounting.profile, cfg)
    tr = {k: torch.from_numpy(v) for k, v in raw.items()}
    adv, target = gae(
        tr["reward"] / cfg["reward_scale"],
        tr["old_value"],
        torch.from_numpy(following),
        tr["terminated"],
        tr["truncated"],
        tr["valid"],
        gamma=cfg["gamma"],
        lam=cfg["gae_lambda"],
        duration=tr["duration"]
        if accounting and accounting.study["ppo"]["discount"] == "time"
        else None,
    )
    keep = tr["valid"].reshape(-1)
    if queries is not None and not keep.all():
        queries = queries[keep]
    samples = {k: tr[k].reshape(-1)[keep] for k in ("actions", "old_logp", "old_value")}
    samples["advantage"] = normalize(adv.reshape(-1)[keep])
    samples["target"] = target.reshape(-1)[keep]
    if accounting and accounting.study["model"]["auxiliary"] != "H0":
        from .intervals import delayed_labels

        y, ok = delayed_labels(raw, accounting.study["model"]["survival_h"])
        samples["aux_target"] = torch.from_numpy(y.reshape(-1, 2))[keep]
        samples["aux_valid"] = torch.from_numpy(ok.reshape(-1, 2))[keep]
    selected = {
        k: v.reshape((-1,) + v.shape[2:])[keep.numpy()] for k, v in inputs.items()
    }
    duration = time.perf_counter() - start
    var = samples["target"].var(unbiased=False)
    ev = (
        None
        if var < 1e-8
        else float(
            1 - (samples["target"] - samples["old_value"]).var(unbiased=False) / var
        )
    )
    ticks = int(raw["ticks"].sum())
    cache_bytes = queries.numel() * queries.element_size() if queries is not None else 0
    metrics = dict(
        **sensor,
        **spatial,
        cache_bytes=cache_bytes,
        collect_s=duration,
        actor_ms=inference * 1000 / T,
        physics_s=physics,
        actor_s=inference,
        rollout_bytes=cache_bytes
        + sum(a.nbytes for a in (*inputs.values(), *raw.values(), *selected.values()))
        + sum(np.asarray(a).nbytes for ob in finals.values() for a in ob.values()),
        physics_ticks=ticks,
        physics_ticks_s=ticks / duration,
        env_decisions_s=T * e / duration,
        reward=float(raw["reward"][raw["valid"]].mean()),
        invalid=int((~raw["valid"]).sum()),
        truncated=int(raw["truncated"].sum()),
        episodes=len(scores),
        score_mean=float(np.mean(scores)) if scores else None,
        score_peak=max(scores, default=None),
        score_sum=sum(scores),
        top_games=top_games if worlds.web else None,
        score_median=float(np.median(scores)) if scores else None,
        episode_length=float(np.mean(lengths)) if lengths else None,
        explained_variance=ev,
        histogram=np.bincount(
            samples["actions"].numpy(), minlength=net.spec.actions
        ).tolist(),
    )
    if accounting:
        wait = ~raw["is_drop"]
        if spatial:
            metrics.update(
                target_mean=float(target.mean()),
                target_std=float(target.std(unbiased=False)),
                target_p95=float(np.percentile(target.numpy(), 95)),
                advantage_p95=float(np.percentile(adv.numpy(), 95)),
                legal_entropy_max=float(np.log(selected["action_mask"].sum(-1)).mean()),
            )
        gamma = cfg["gamma"] ** tr["duration"]
        td = (
            tr["reward"] / cfg["reward_scale"]
            + gamma * torch.from_numpy(following)
            - tr["old_value"]
        )
        metrics.update(
            cycle_events=int(raw["removals"].sum()),
            drops=int(raw["is_drop"].sum()),
            waits=int(wait.sum()),
            wait_score=int(raw["raw_score"][wait].sum()),
            wait_ticks=int(raw["ticks"][wait].sum()),
            raw_score=int(raw["raw_score"].sum()),
            removal_bonus=float(raw["bonus"].sum()),
            potential_delta=float(raw["potential"].sum()),
            elapsed_ticks_median=float(np.median(raw["ticks"])),
            gae_mean=float(adv.mean()),
            gae_std=float(adv.std(unbiased=False)),
            td_abs=float(td.abs().mean()),
            return_mae=float((target - tr["old_value"]).abs().mean()),
            score_per_drop=float(raw["raw_score"].sum())
            / max(1, int(raw["is_drop"].sum())),
        )
        if "aux_target" in samples:
            for i, key in enumerate(("cycle", "survival")):
                ok = samples["aux_valid"][:, i]
                metrics[key + "_labels"] = int(ok.sum())
                metrics[key + "_positives"] = int(samples["aux_target"][:, i][ok].sum())
    if getattr(worlds, "curriculum", None):
        if worlds.curriculum.adaptive:
            schedule = worlds.curriculum.adaptive
            metrics.update(
                curriculum_level=schedule.level,
                ordinary_games=schedule.total,
                probability_empty=schedule.mixture[0],
                probability_mid=schedule.mixture[1],
                probability_late=schedule.mixture[2],
            )
        metrics.update(
            {"starts_" + k: int(v) for k, v in worlds.curriculum.counts.items()}
        )
    return Rollout(selected, samples, version, raw, finals, metrics, queries)
