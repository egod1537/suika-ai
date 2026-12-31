"""Describe board geometry from sealed validation or selected training replays."""

from collections import Counter

import numpy as np

from experiment_runtime.studies import CLASSIC
from experiment_runtime.worker import read
from perception.data.schemas import digest, write_json

from .cycles import Cycles, geometry, is_double, world_objects
from .fruit_ledger import FruitLedger, current_type
from .intervals import legal_mask
from .state import seed_for
from .study_eval import check_env


def relations(objects, p, gap, small):
    """Count undirected pairs. An obstacle must intersect the open center segment."""
    a = np.asarray(objects, float).reshape(-1, 3)
    if not len(a):
        return dict(pairs=0, accessible=0, touching=0, contacts=0, wedged=0)
    if (
        not np.isfinite(a).all()
        or (a[:, 2] < 0).any()
        or (a[:, 2] >= len(p.radii)).any()
        or (a[:, 2] != np.floor(a[:, 2])).any()
    ):
        raise ValueError("invalid observed geometry")
    xy = a[:, :2]
    k = a[:, 2].astype(int)
    r = np.asarray(p.radii)[k]
    d = xy[None, :, :] - xy[:, None, :]
    near = (np.square(d).sum(-1) <= (r[:, None] + r[None, :] + gap) ** 2) & ~np.eye(
        len(a), dtype=bool
    )
    same = k[:, None] == k[None, :]
    i, j = np.nonzero(np.triu(same, 1))
    direction = d[i, j]
    length = np.square(direction).sum(1)
    t = (d[i] * direction[:, None, :]).sum(-1) / np.maximum(length, 1e-9)[:, None]
    dist2 = np.square(d[i] - t[..., None] * direction[:, None, :]).sum(-1)
    occluded = (t > 0) & (t < 1) & (dist2 < np.square(r)[None, :])
    b = np.arange(len(i))
    occluded[b, i] = False
    occluded[b, j] = False
    larger = near & (r[None, :] > r[:, None])
    wedged = (
        (r <= small)
        & (larger & (d[:, :, 0] > 0)).any(1)
        & (larger & (d[:, :, 0] < 0)).any(1)
    )
    return dict(
        pairs=len(i),
        accessible=int((~occluded.any(1)).sum()),
        touching=int(near[i, j].sum()),
        contacts=int(near.sum() // 2),
        wedged=int(wedged.sum()),
    )


class FirstTop:
    """Observe the first top-tier object at decision boundaries until identity is lost."""

    def __init__(self, p, lags):
        self.p = p
        self.lags = tuple(lags)
        self.closed = False
        self.first = None
        self.samples = []

    def step(self, info, board):
        if self.closed:
            return
        p = self.p
        for event in info["merge_events"]:
            if event["result_type"] == p.K - 1:
                if self.first is not None:
                    # No GT identifiers: two simultaneous tops would be ambiguous.
                    self.closed = True
                    return
                self.first = dict(
                    drop=info["turn"],
                    tick=event["tick"],
                    x=event["x"] / p.width,
                    y=event["y"] / p.height,
                )
            if is_double(event, p):
                self.closed = True
                return
        if self.first is None:
            return
        top = board[board[:, 2] == p.K - 1]
        if len(top) != 1:
            raise ValueError("top-tier trace lost")
        x, y = map(float, top[0, :2])
        self.samples.append(
            dict(
                drops_since=info["turn"] - self.first["drop"],
                ticks_since=info["total_physics_ticks"] - self.first["tick"],
                x=x / p.width,
                y=y / p.height,
                wall_gap=min(x, p.width - x) - p.radii[-1],
                floor_gap=y - p.radii[-1],
                companions=int(np.count_nonzero(board[:, 2] == p.K - 2)),
            )
        )

    def summary(self):
        if self.first is None:
            return None
        return dict(
            birth=self.first,
            samples=len(self.samples),
            after={
                str(k): next((s for s in self.samples if s["drops_since"] == k), None)
                for k in (0, *self.lags)
            },
            last=self.samples[-1] if self.samples else None,
            min_wall_gap=min((s["wall_gap"] for s in self.samples), default=None),
            max_horizontal_change=max(
                (abs(s["x"] - self.first["x"]) for s in self.samples), default=None
            ),
            max_companions=max((s["companions"] for s in self.samples), default=None),
            closed=self.closed,
        )


def training_replay(index, row, study, env, stopping):
    cfg, exp = study["env"], study["experiment"]
    p = check_env(env, cfg)
    track = FirstTop(p, exp["track_after_drops"])
    ob, _ = env.reset(row["seed"])
    inventory = FruitLedger(p)
    score = ticks = removals = 0
    actions = row["actions"]
    for i, a in enumerate(actions, 1):
        if stopping():
            raise InterruptedError
        if not env.can_drop() or type(a) is not int or not 0 <= a < p.actions:
            raise ValueError("illegal historical action")
        current = current_type(ob, p)
        ob, reward, term, trunc, info = env.step_classic_interval(
            drop_bin=a, hold_ticks=cfg["fixed_hold_ticks"]
        )
        score += int(reward)
        ticks += info["physics_ticks"]
        if (
            info["error"]
            or trunc
            or term != (i == len(actions))
            or score != info["score"]
            or ticks != info["total_physics_ticks"]
            or info["turn"] != i
        ):
            raise ValueError("historical turn mismatch")
        board = world_objects(ob, p)
        inventory.step(current, info, board)
        track.step(info, board)
        removals += sum(is_double(m, p) for m in info["merge_events"])
    if score != row["score"] or track.first is None:
        raise ValueError("missing top or historical score mismatch")
    return dict(
        episode=index,
        seed=row["seed"],
        trajectory=row["trajectory"],
        camera_fold=row["split"],
        source=row["source"],
        score=score,
        ticks=ticks,
        drops=len(actions),
        removals=removals,
        motion=track.summary(),
        inventory=inventory.report(removals),
    )


def training_audit(c, study, env):
    from experiment_runtime.rare import histories

    games = histories(c)
    exp = study["experiment"]
    if len(games) != exp["max_games"] or exp["split"] != "train":
        raise ValueError("training corpus mismatch")
    episodes = []
    for i, game in enumerate(games):
        episodes.append(training_replay(i, game, study, env, c.stopping))
        c.progress("diagnostics", i + 1, len(games), "games")
    result = dict(
        n=len(episodes),
        first_tops=len(episodes),
        observed_removals=sum(row["removals"] for row in episodes),
        samples=sum(row["motion"]["samples"] for row in episodes),
        selected_for_top=True,
    )
    write_json(c.path / "diagnostics.json", dict(summary=result, episodes=episodes))
    c.output("diagnostics", "diagnostics.json")
    return result


def replay(row, study, env, stopping):
    cfg = study["env"]
    e = study["experiment"]
    p = check_env(env, cfg)
    idx = row["episode"]
    seed = seed_for("nm-game", e["split"], study["seeds"][e["split"]], idx)
    if (
        row["seed"] != seed
        or row["split"] != e["split"]
        or row["illegal"]
        or not 0 < len(row["actions"]) == row["decisions"] <= cfg["decision_limit_eval"]
        or len(row["durations"]) != row["decisions"]
    ):
        raise ValueError("unexpected validation trace")
    ob, _ = env.reset(seed)
    ledger = Cycles(idx, row["model_version"], p, cfg)
    inventory = FruitLedger(p)
    track = FirstTop(p, e["track_after_drops"])
    audit = None
    if "choice_radius" in e:
        from .choice_audit import ChoiceAudit

        audit = ChoiceAudit(env, p, e["choice_radius"])
    successive = drops = ticks = score = 0
    events = Counter()
    first = last = None
    terminal = False
    for i, (act, duration) in enumerate(
        zip(row["actions"], row["durations"], strict=True), 1
    ):
        if stopping():
            raise InterruptedError
        if terminal or not env.can_drop():
            raise ValueError("unexpected action boundary")
        mask = legal_mask(ob["action_mask"], cfg, drops, successive)
        if type(act) is not int or not 0 <= act < len(mask) or not mask[act]:
            raise ValueError("illegal sealed action")
        if audit:
            audit.observe(ob, act)
        if act < p.actions:
            kw = dict(
                drop_bin=act,
                hold_ticks=cfg["fixed_hold_ticks"]
                if cfg["hold_mode"] == "fixed_drop"
                else 0,
            )
            successive = 0
        else:
            kw = dict(wait_ticks=cfg["wait_ticks"][act - p.actions])
            successive += 1
        current = current_type(ob, p) if act < p.actions else None
        ob, reward, term, trunc, info = env.step_classic_interval(**kw)
        terminal = term or trunc
        ledger.step(info, i)
        score += int(reward)
        ticks += duration
        drops += int(act < p.actions)
        if (
            info["error"]
            or info["score"] != score
            or ticks != info["total_physics_ticks"]
            or drops != info["turn"]
            or duration != info["physics_ticks"]
        ):
            raise ValueError("interval replay drift")
        board = world_objects(ob, p)
        inventory.step(current, info, board)
        track.step(info, board)
        counts = relations(board, p, study["model"]["contact_gap"], e["small_radius"])
        g = geometry(board, p, cfg)
        risky = g["clearance"] < e["minimum_clearance"]
        if audit:
            audit.outcome(info, reward, risky)
        merges = len(info["merge_events"])
        events.update(counts)
        events.update(
            samples=1,
            merge_steps=int(merges > 0),
            chain_steps=int(merges >= 2),
            risk_steps=int(risky),
            risk_merges=int(risky and merges > 0),
            wedge_steps=int(counts["wedged"] > 0),
        )
        last = dict(
            decision=i,
            drop=drops,
            tick=ticks,
            score=score,
            merges=merges,
            **counts,
            **g,
        )
        if ledger.highest == p.K - 1 and first is None:
            first = dict(last)
    won = len(ledger.rows)
    if (row["termination_reason"] == "gameover") != bool(term) or (
        ticks,
        score,
        drops,
        won,
        ledger.merges,
    ) != (
        row["ticks"],
        row["score"],
        row["drops"],
        row["number_removed"],
        row["merges"],
    ):
        raise ValueError("sealed episode summary mismatch")
    ledger.finish(ticks, drops, row["decisions"], "gameover" if term else "censored")
    if ledger.rows != row["cycles"]:
        raise ValueError("cycle event drift")
    fruits = inventory.report(won)
    if "inventory" in row and fruits != row["inventory"]:
        raise ValueError("recorded inventory drift")
    return dict(
        episode=idx,
        seed=seed,
        motion=track.summary(),
        model=row["model_version"],
        termination=row["termination_reason"],
        final=last,
        first_top=first,
        first_xy=ledger.rows[0]["first_watermelon"],
        totals=dict(events),
        removals=won,
        inventory=fruits,
        **(dict(choices=audit.summary(drops, score)) if audit else {}),
    )


def run(c):
    from merge_sim import Simulator

    study = c.options["study"]
    e = study["experiment"]
    if "training_collection" in e:
        return training_audit(c, study, Simulator(CLASSIC))
    source = c.input("dataset")
    traces = read(source)
    if not 0 < len(traces) <= e["max_games"] or any(
        r["episode"] != i for i, r in enumerate(traces)
    ):
        raise ValueError("invalid cohort size or order")
    env = Simulator(CLASSIC)
    episodes = []
    totals = Counter()
    for r in traces:
        episode = replay(r, study, env, c.stopping)
        episodes.append(episode)
        totals.update(episode["totals"])
        c.progress("diagnostics", len(episodes), len(traces), "games")
    result = dict(
        n=len(traces),
        score_source=digest(source),
        samples=totals["samples"],
        first_tops=sum(x["first_top"] is not None for x in episodes),
        observed_removals=sum(x["removals"] for x in episodes),
        accessible_fraction=totals["accessible"] / totals["pairs"]
        if totals["pairs"]
        else None,
        mean_contacts=totals["contacts"] / totals["samples"],
        wedge_fraction=totals["wedge_steps"] / totals["samples"],
        risk_merges=totals["risk_merges"],
        chain_steps=totals["chain_steps"],
    )
    write_json(
        c.path / "diagnostics.json",
        dict(summary=result, totals=dict(totals), episodes=episodes),
    )
    c.output("diagnostics", "diagnostics.json")
    return result
