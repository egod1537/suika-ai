"""Offline scoring of sealed browser traces. No dependency from the RGB worker."""

import math
from collections import Counter

import numpy as np

from experiment_runtime.worker import read
from perception.adapters.web import CLASSIC
from perception.data.schemas import digest, write_json

from .cycles import Cycles, world_objects
from .fruit_ledger import FruitLedger, current_type
from .state import Profile, seed_for


def cohort(trace, cfg):
    rows = trace["episodes"]
    suite = cfg["suite"]
    if (
        trace["format"] != "web-actions-v1"
        or trace["suite"] != suite
        or not 1 <= len(rows) <= cfg["max_games"]
    ):
        raise ValueError("unexpected browser cohort")
    offsets = range(0, 100 - len(rows) + 1, 20)
    for start in offsets:
        if all(
            r["seed"] == seed_for("game", suite, cfg["suite_seed"], start + i)
            for i, r in enumerate(rows)
        ):
            return start, rows
    raise ValueError("browser seed or order drift")


def replay(index, row, bundle, cfg, env, witness, p, stopping):
    """Reconstruct release time and the entire observed pause after each drop.

    The journal witness follows physical ticks and verifies the post-command
    hashes. The independent interval reader supplies sliced merge events and
    exact boards at removals. A delay in drawing the guide is not an actor wait.
    """
    cmds = row["commands"]
    n, end = row["length"], row["game_ticks"]
    if (
        type(n) is not int
        or type(end) is not int
        or not 0 <= len(cmds) == n <= p.max_turns
        or not 0 <= end <= 500000
        or (not n and (end or not row["error"]))
    ):
        raise ValueError("invalid browser bounds")
    ob, _ = env.reset(row["seed"])
    witness.reset(row["seed"])
    inventory = FruitLedger(p)
    ledger = Cycles(index, bundle, p, cfg)
    tick = 0
    trunc = False
    hold = []
    totals = Counter()
    after = cfg["fixed_hold_ticks"]
    reason = "observation_failure" if row["error"] else "censored"
    for i, cmd in enumerate(cmds, 1):
        if stopping():
            raise InterruptedError
        a, x = cmd["action"], cmd["position"]
        goal = cmds[i]["tick"] if i < n else end
        if (
            type(cmd["tick"]) is not int
            or type(goal) is not int
            or cmd["tick"] != tick
            or not tick < goal <= end
            or type(a) is not int
            or not 0 <= a < p.actions
            or type(x) not in (float, int)
            or not math.isfinite(x)
            or abs(witness.action_position(a) - x) > 2e-6
            or not witness.can_drop()
            or not env.can_drop()
        ):
            raise ValueError("invalid browser command")
        witness.begin_desktop_decision_at_position(a, x)
        if witness.state_hash() != cmd["after"]:
            raise ValueError("post-drop hash drift")
        for _ in range(goal - tick):
            if witness.is_finished():
                raise ValueError("advance after termination")
            witness.tick()
        # The recorded float can differ from a recomputed bin by a few ULPs.
        # Replay accepts only the calibrated web or native rounding for this bin.
        current = current_type(ob, p)
        ob, _, term, trunc, info = env.replay_classic_drop(a, x)
        inventory.step(current, info, world_objects(ob, p))
        ledger.step(info, i)
        release = tick = info["total_physics_ticks"]
        if tick > goal:
            raise ValueError("drop not released at next observation")
        totals["release_score"] += sum(m["points"] for m in info["merge_events"])
        while tick < goal:
            if stopping():
                raise InterruptedError
            if term or trunc or not env.can_drop():
                raise ValueError("invalid release window")
            normal = release + after - tick
            step = min(goal - tick, normal if normal > 0 else p.hz, p.hz)
            ob, points, term, trunc, info = env.step_classic_interval(wait_ticks=step)
            inventory.step(None, info, world_objects(ob, p))
            ledger.step(info, i)
            bucket = "extra" if normal <= 0 else "nominal"
            totals[bucket + "_ticks"] += info["physics_ticks"]
            totals[bucket + "_score"] += int(points)
            totals[bucket + "_merges"] += len(info["merge_events"])
            if info["total_physics_ticks"] <= tick:
                raise ValueError("stalled clock")
            tick = info["total_physics_ticks"]
        if (
            tick != goal
            or info["turn"] != i
            or info["error"]
            or env.state_hash() != witness.state_hash()
        ):
            raise ValueError("interval and browser disagree")
        if i < n:
            # The last interval ends at game over, an interruption or a cap,
            # so only complete release-to-next-drop windows measure timing.
            hold.append(tick - release)
        if term and not row["error"]:
            reason = "gameover"
    if (
        witness.state_hash() != row["final_hash"]
        or ledger.score != row["score"]
        or bool(row["terminal"]) != (env.is_finished() and not trunc)
        or ledger.score
        != sum(totals[k + "_score"] for k in ("release", "nominal", "extra"))
    ):
        raise ValueError("browser final result drift")
    removed = len(ledger.rows)
    ledger.finish(tick, n, n, reason)
    return dict(
        episode=index,
        seed=row["seed"],
        drops=n,
        ticks=tick,
        score=ledger.score,
        status=reason,
        first_xy=ledger.rows[0]["first_watermelon"],
        removed=removed,
        inventory=inventory.report(removed),
        merges=ledger.merges,
        intervals=hold,
        timing=dict(totals),
        cycles=ledger.rows,
    )


def summarize(episodes, fixed):
    full = [r for r in episodes if r["status"] == "gameover"]
    delays = [t for r in full for t in r["intervals"]]
    totals = Counter()
    for r in full:
        totals.update(r["timing"])
    return dict(
        n=len(episodes),
        completed=len(full),
        failures=sum(r["status"] == "observation_failure" for r in episodes),
        censored=sum(r["status"] == "censored" for r in episodes),
        completed_tops=sum(r["first_xy"] is not None for r in full),
        removals=sum(r["removed"] for r in full),
        windows=len(delays),
        nominal_hold=fixed,
        hold_median=float(np.median(delays)) if delays else None,
        hold_p95=float(np.percentile(delays, 95)) if delays else None,
        hold_exact=sum(t == fixed for t in delays),
        hold_over=sum(t > fixed for t in delays),
        extra_points=totals["extra_score"],
        extra_merges=totals["extra_merges"],
        extra_ticks=totals["extra_ticks"],
    )


def run(c):
    from merge_sim import Simulator

    study = c.options["study"]
    cfg = study["env"]
    src = c.input("checkpoint")
    trace = read(src)
    start, rows = cohort(trace, study["experiment"])
    env, witness = (Simulator(CLASSIC, debug_events=True) for _ in range(2))
    p = Profile.of(env, CLASSIC, classic=True)
    episodes = []
    for i, row in enumerate(rows):
        episodes.append(
            replay(start + i, row, trace["bundle"], cfg, env, witness, p, c.stopping)
        )
        c.progress("web_diagnostics", i + 1, len(rows), "games")
    result = summarize(episodes, cfg["fixed_hold_ticks"])
    write_json(
        c.path / "diagnostics.json",
        dict(
            trace_hash=digest(src),
            bundle=trace["bundle"],
            web_environment=digest(CLASSIC),
            suite=trace["suite"],
            summary=result,
            episodes=episodes,
        ),
    )
    c.output("diagnostics", "diagnostics.json")
    return result
