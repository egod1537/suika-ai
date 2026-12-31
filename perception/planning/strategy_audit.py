"""Replay sealed validation actions for descriptive board geometry outside the policy."""

from collections import Counter

import numpy as np

from experiment_runtime.studies import CLASSIC
from experiment_runtime.worker import read
from perception.data.schemas import digest, write_json

from .cycles import Cycles, geometry, world_objects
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
        counts = relations(board, p, study["model"]["contact_gap"], e["small_radius"])
        g = geometry(board, p, cfg)
        risky = g["clearance"] < e["minimum_clearance"]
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
    return dict(
        episode=idx,
        model=row["model_version"],
        termination=row["termination_reason"],
        final=last,
        first_top=first,
        first_xy=ledger.rows[0]["first_watermelon"],
        totals=dict(events),
        removals=won,
    )


def run(c):
    from merge_sim import Simulator

    study = c.options["study"]
    e = study["experiment"]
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
