"""Classic study adapters for Worlds. Bookkeeping stays on the collection side."""

from copy import deepcopy

import numpy as np

from experiment_runtime.studies import CLASSIC

from .cycles import Cycles
from .intervals import components, dispatch, legal_mask
from .public_state import visible
from .state import Profile, seed_for


def slot(ob, i):
    return {k: v[i] for k, v in ob.items()}


def oracle_motion(rows, mask):
    # The native observer emits no IDs or privileged game context. Keep
    # diagnostics outside the actor and in the same order as Observe().
    if len(rows) != len(mask):
        raise ValueError("motion batch")
    x = np.zeros(mask.shape + (6,), np.float32)
    ok = np.zeros_like(x, bool)
    for i, labels in enumerate(rows):
        if len(labels) != int(mask[i].sum()):
            raise ValueError("motion row count")
        if not labels:
            continue
        data = np.asarray(labels, dtype=np.float32)
        if data.shape != (len(labels), 7) or not np.isin(data[:, 6], (0, 1)).all():
            raise ValueError("motion labels")
        x[i, mask[i]] = data[:, :6]
        ok[i, mask[i]] = data[:, 6, None].astype(bool)
    return x, ok


class Accounting:
    def __init__(self, worlds, study):
        from merge_sim import Simulator

        self.study = study
        self.env = study["env"]
        self.n = worlds.count
        self.profile = Profile.of(Simulator(CLASSIC), CLASSIC, classic=True)
        self.drops = [0] * self.n
        self.waits = [0] * self.n
        self.ticks = [0] * self.n
        self.boundaries = []
        self.measure = study["model"]["feature_set"] in ("F2", "F3")
        if self.measure and (
            study["model"]["observation"] != "oracle"
            or study["model"]["curriculum"] != "C0"
            or self.env["hold_mode"] != "fixed_drop"
        ):
            raise ValueError("motion oracle needs the fixed, unperturbed interval")
        self.labels = [[] for _ in range(self.n)]
        self.logs = [Cycles(i, 0, self.profile, self.env) for i in range(self.n)]

    def inputs(self, batch, spec, final=False, labels=None):
        if not hasattr(spec, "wait_ticks"):
            return batch
        return visible(
            batch,
            spec,
            armed=False if final else np.array(self.drops) > 0,
            successive=0 if final else self.waits,
            motion=oracle_motion(labels if final else self.labels, batch["object_mask"])
            if self.measure
            else None,
            allow_empty_mask=final,
        )

    def state(self):
        return deepcopy(
            dict(
                **(dict(motion=self.labels) if self.measure else {}),
                drops=self.drops,
                waits=self.waits,
                ticks=self.ticks,
                cycles=[
                    dict(
                        episode=q.episode,
                        start=q.start,
                        first=q.first,
                        score=q.score,
                        highest=q.highest,
                        merges=q.merges,
                        rows=q.rows,
                    )
                    for q in self.logs
                ],
            )
        )

    def restore(self, stored):
        if self.measure:
            self.labels = deepcopy(stored["motion"])
        for k in ("drops", "waits", "ticks"):
            if len(stored[k]) != self.n:
                raise ValueError("slot mismatch")
            setattr(self, k, stored[k].copy())
        for log, s in zip(self.logs, stored["cycles"], strict=True):
            for k in (
                "episode",
                "start",
                "first",
                "score",
                "highest",
                "merges",
                "rows",
            ):
                setattr(log, k, deepcopy(s[k]))

    def step(self, worlds, actions, replay=False):
        if replay:
            choices = [
                (a, None) if a < 512 else (None, self.env["wait_ticks"][a - 512])
                for a in actions
            ]
        else:
            choices = dispatch(
                actions,
                legal_mask(worlds.obs["action_mask"], self.env, self.drops, self.waits),
                self.env,
            )
        return worlds.env.step_classic_interval(
            choices,
            hold_ticks=worlds.spec.hold_ticks,
            training_labels=self.measure and not replay,
        )

    def apply(self, worlds, actions, ob, reward, term, trunc, details, version, values):
        reset = []
        for i, info in enumerate(details):
            if info["error"]:
                raise ValueError("invalid Classic transition")
            drop = bool(actions[i] < self.env["drop_positions"])
            turns = len(worlds.history[i]) + 1
            tick = info["total_physics_ticks"]
            if (
                self.ticks[i] + info["physics_ticks"] != tick
                or self.drops[i] + drop != info["turn"]
            ):
                raise ValueError("incorrect action counters")
            self.ticks[i] = tick
            self.drops[i] = info["turn"]
            self.waits[i] = 0 if drop else self.waits[i] + 1
            info.update(
                is_drop=drop, decision_index=turns, cycle_id=len(self.logs[i].rows)
            )
            if not (term[i] or trunc[i]) and (
                turns >= self.env["max_decisions"] or tick >= self.env["max_ticks"]
            ):
                final = {k: v.copy() for k, v in slot(ob, i).items()}
                final["action_mask"][:] = False
                info.update(
                    final_observation=final,
                    reset_seed=seed_for(
                        "bounded-reset", worlds.seeds[i], worlds.episodes[i]
                    ),
                    termination_reason="decision_limit"
                    if turns >= self.env["max_decisions"]
                    else "tick_limit",
                )
                trunc[i] = True
                reset.append(i)
            before = after = None
            if self.study["reward"]["residual_weight"]:
                before = slot(worlds.obs, i)
                after = (
                    info["final_observation"] if term[i] or trunc[i] else slot(ob, i)
                )
            info["learning"] = components(
                info,
                int(reward[i]),
                self.profile,
                self.study,
                before=before,
                after=after,
                terminal=bool(term[i]),
            )
            log = self.logs[i]
            log.model = version
            at = len(log.rows)
            value = float(values[i]) if values is not None else None
            log.step(info, turns, value)
            # The native adapter emits disjoint tick slices. Forget old IDs at the next boundary.
            log.seen.clear()
            ended = term[i] or trunc[i]
            if self.measure:
                self.labels[i] = [] if ended else info.get("training_motion", [])
            if ended:
                log.finish(
                    tick,
                    info["turn"],
                    turns,
                    "gameover" if term[i] else "censored",
                    value=value,
                )
                self.drops[i] = self.waits[i] = self.ticks[i] = 0
                self.logs[i] = Cycles(
                    log.episode + self.n, version, self.profile, self.env
                )
            for row in log.rows[at:]:
                if worlds.curriculum:
                    row.update(
                        start_kind=(worlds.curriculum.prefix(i) or {}).get(
                            "kind", "empty"
                        ),
                        left_censored=bool(
                            worlds.curriculum.prefix(i) and row["cycle_id"] == 0
                        ),
                    )
                self.boundaries.append(
                    row | dict(seed=worlds.seeds[i], slot=i, policy_version=version)
                )
        if reset:
            obs, _ = worlds.env.reset_at(
                reset, [details[i]["reset_seed"] for i in reset]
            )
            for k, v in obs.items():
                ob[k][reset] = v
