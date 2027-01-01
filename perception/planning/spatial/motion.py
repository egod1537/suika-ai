"""Separate Classic timing analyses. The primary PPO protocol remains fixed at 16 ticks."""

import argparse
import base64
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.long_horizon.statistics import describe, paired, paired_games
from planning.state import seed_for

from .futures import LEGACY, actor_move, legacy, new_world
from .motion_key import MIN_SPEED
from .selected import PROFILE, case, speed

MODES = ("fixed16", "fixed28", "fixed40", "speed28", "speed40", "cascade")
LAGS = (16, 28, 40, 55)
REFERENCE = (
    "w1/7/28",
    "3:w1/7/28",
    "3:w1/11/28",
    "w1/7/0",
    "w1/7/55",
    "no-next/7/28",
    "no-links/7/28",
)


def extra(mode, t, v):
    """A decision after +16 may leave the next drop immediately available."""
    if mode not in MODES or t not in (16, 28, 40) or v < 0 or not math.isfinite(v):
        raise ValueError("unknown timing rule")
    if mode.startswith("fixed"):
        return max(0, int(mode[5:]) - t)
    if v < MIN_SPEED:
        return 0
    if mode == "cascade":
        return 12 if t < 40 else 0
    return max(0, int(mode[5:]) - t)


def act(env, **kw):
    ob, r, term, trunc, info = env.step_classic_interval(**kw)
    if info["error"] or r != sum(m["points"] for m in info["merge_events"]):
        raise ValueError("invalid interval")
    return ob, int(r), term, trunc, info


def check_wait(before, part, turn, spawn):
    """Gameover can hide the current fruit. A surviving preview cannot change on Wait."""
    after, _, term, cut, info = part
    if info["turn"] != turn:
        raise ValueError("wait changed the drop count")
    for i in (0, spawn):
        a = before["global"][i : i + spawn]
        b = after["global"][i : i + spawn]
        if not np.array_equal(a, b) and not ((term or cut) and np.all(b == 0)):
            raise ValueError("wait changed a public token")


def timing_game(env, p, actor, seed, mode):
    ob, _ = env.reset(seed)
    trace = []
    clears = points = ticks = wait_calls = wait_points = 0
    top = False
    termination = None
    observed = set()
    for _ in range(p.max_turns):
        token = int(ob["global"][: p.S].argmax())
        a = actor_move(actor, ob)
        if not ob["action_mask"][a]:
            raise ValueError("illegal action")
        parts = [act(env, drop_bin=a, hold_ticks=16)]
        commands = []
        t = 16
        while not any(parts[-1][2:4]):
            public = parts[-1][0]
            v = speed(public, p)
            wait = extra(mode, t, v)
            if not wait:
                break
            commands.append([t, round(v, 6), wait])
            q = act(env, wait_ticks=wait)
            check_wait(public, q, parts[0][-1]["turn"], p.S)
            wait_calls += 1
            wait_points += q[1]
            parts.append(q)
            t += wait
        for ob, gain, term, trunc, info in parts:
            points += gain
            ticks += info["physics_ticks"]
            for m in info["merge_events"]:
                k = (m["tick"], m["first"], m["second"])
                if k in observed:
                    raise ValueError("repeated event")
                observed.add(k)
                clears += is_double(m, p)
                top |= m["result_type"] == p.K - 1
        trace.append(
            dict(
                action=a,
                token=token,
                waits=commands,
                score=points,
                ticks=ticks,
                removed=clears,
            )
        )
        if term or trunc:
            termination = "gameover" if term else "drop_limit"
            break
    if (
        points != env.score
        or ticks != info["total_physics_ticks"]
        or len(trace) != info["turn"]
    ):
        raise ValueError("timing accounting mismatch")
    return dict(
        seed=seed,
        mode=mode,
        score=points,
        drops=len(trace),
        ticks=ticks,
        trace=trace,
        termination_reason=termination or "drop_limit",
        watermelon=bool(top),
        number_removed=clears,
        extra_waits=wait_calls,
        extra_wait_points=wait_points,
        decisions=wait_calls + len(trace),
    )


def pair_prefix(games):
    tokens = max((r["tokens"] for r in games), key=len)
    if any(r["tokens"] != tokens[: len(r["tokens"])] for r in games):
        raise ValueError("different public streams")


def prospective(folder, n):
    env, p = new_world()
    path = folder / "inputs/legacy.pt"
    if digest(path) != LEGACY or p.actions != 512 or p.hz != 50:
        raise ValueError("unknown frozen actor or profile")
    actor = legacy(path)
    root = folder / "motion-v2"
    root.mkdir(exist_ok=True)
    spec = dict(
        profile=p.config_hash,
        actor=LEGACY,
        arms=MODES,
        threshold=MIN_SPEED,
        unit="ticks after ready",
        implementation=digest(Path(__file__)),
        panel="spatial-motion-probe-v1",
        search_calls=0,
    )
    sig = digest_obj(spec)
    groups = defaultdict(list)
    for i in range(n):
        seed = seed_for(spec["panel"], i)
        target = root / f"{i:03}.json"
        if not target.exists():
            games = [timing_game(env, p, actor, seed, mode) for mode in MODES]
            write_json(target, dict(contract=sig, games=games))
        record = json.loads(target.read_bytes())
        records = record["games"]
        if (
            record["contract"] != sig
            or [q["mode"] for q in records] != list(MODES)
            or any(q["seed"] != seed for q in records)
        ):
            raise ValueError("stale timing trial")
        pair_prefix([dict(tokens=[t["token"] for t in q["trace"]]) for q in records])
        for game in records:
            del game["trace"]
            groups[game["mode"]].append(game)
        if not i or (i + 1) % 8 == 0:
            print(i + 1, n, [r["score"] for r in records], flush=True)
    contrasts = [("fixed16", m) for m in MODES[1:]] + [
        ("fixed28", "speed28"),
        ("fixed40", "speed40"),
        ("fixed40", "cascade"),
    ]
    report = dict(
        spec=spec,
        n=n,
        contract=sig,
        outcomes={
            k: describe(v)
            | dict(
                waits=sum(q["extra_waits"] for q in v),
                drops=sum(q["drops"] for q in v),
                decisions=sum(q["decisions"] for q in v),
            )
            for k, v in groups.items()
        },
        contrasts={
            b + "-" + a: {
                metric: paired_games({0: groups[a]}, {0: groups[b]}, metric)
                for metric in ("score", "drops", "ticks", "number_removed")
            }
            for a, b in contrasts
        },
    )
    write_json(folder / f"motion-probe-{n}.json", report)
    for k, v in report["outcomes"].items():
        print(k, v["mean"], v["mean_drops"], v["score_per_second"], v["clears"])


def key(r):
    return "/".join(r[k] for k in ("mode", "base", "delay"))


def snapshot(env):
    obs = env.frame_state()["objects"]
    return (
        env.score,
        max((math.hypot(r["vx"], r["vy"]) for r in obs), default=0.0),
        {r["id"]: (r["x"], r["y"]) for r in obs},
    )


def motion_changes(samples):
    score, _, final = samples[55]
    counts = Counter(turns=1)
    for t in LAGS[:-1]:
        old, v, xy = samples[t]
        changed = xy.keys() != final.keys() or any(
            math.dist(value, final[k]) >= 0.23 for k, value in xy.items()
        )
        for metric, positive in (
            ("fast", v >= MIN_SPEED),
            ("change", changed),
            ("gain", score > old),
            ("fast_change", changed and v >= MIN_SPEED),
        ):
            counts[f"{metric}_{t}"] += int(positive)
    return counts


def archived_game(row, world, p):
    """Verify actual play, including the complete wait at +55 when eligible."""
    seed = int(row["seed"])
    obs, _ = world.reset(seed)
    delay = int(row["delay"])
    birth, clear, tokens = [], [], []
    counts = Counter()
    actions = base64.b64decode(row["actions_b64"], validate=True)
    if len(actions) != int(row["turns"]):
        raise ValueError("incomplete CSV actions")
    for i, a in enumerate(actions, 1):
        tokens.append(int(obs["global"][: p.S].argmax()))
        parts = []
        t = 0
        samples = {}
        for lag in LAGS if delay == 55 else (delay,):
            args = (
                dict(wait_ticks=lag - t) if parts else dict(drop_bin=a, hold_ticks=lag)
            )
            obs, _, term, trunc, info = act(world, **args)
            parts.append(info)
            t = lag
            if term or trunc:
                break
            if delay == 55:
                samples[t] = snapshot(world)
        for part in parts:
            for m in part["merge_events"]:
                if is_double(m, p):
                    clear.append(i)
                if m["result_type"] == p.K - 1:
                    birth.append(i)
        if 55 in samples:
            counts.update(motion_changes(samples))
        if term or trunc:
            break
    if (
        i != len(actions)
        or not term
        or trunc
        or world.score != int(row["score"])
        or info["termination_reason"] != row["end"]
        or info["turn"] != i
        or birth != list(map(int, row["birth"].split()))
        or clear != list(map(int, row["clear"].split()))
    ):
        raise ValueError(f"archived path mismatch for {key(row)} at {seed}")
    return dict(
        arm=key(row),
        seed=seed,
        score=world.score,
        drops=i,
        birth=birth,
        clear=clear,
        checks=int(row["checks"]),
        tokens=tokens,
        motion=dict(counts),
    )


def compare_archive(groups):
    summary = {}
    for k, rows in groups.items():
        summary[k] = dict(
            n=len(rows),
            mean=float(np.mean([r["score"] for r in rows])),
            turns=sum(r["drops"] for r in rows),
            top=sum(bool(r["birth"]) for r in rows),
            clears=sum(len(r["clear"]) for r in rows),
            calls_per_drop=sum(r["checks"] for r in rows)
            / sum(r["drops"] for r in rows),
        )
    counts = Counter()
    for r in groups["w1/7/55"]:
        counts.update(r["motion"])
    speeds = {}
    for t in LAGS[:-1]:
        n = counts["turns"]
        fast = counts[f"fast_{t}"]
        both = counts[f"fast_change_{t}"]
        changed = counts[f"change_{t}"]
        speeds[str(t)] = dict(
            n=n,
            fast=fast,
            changed=changed,
            fast_changed=both,
            gained=counts[f"gain_{t}"],
            changed_if_fast=both / fast if fast else None,
            changed_if_slow=(changed - both) / (n - fast) if n > fast else None,
        )
    contrasts = {}
    for i, j in ((0, 1), (1, 2), (3, 0), (0, 4), (5, 0), (6, 0)):
        a, b = REFERENCE[i], REFERENCE[j]
        contrasts[b + "-" + a] = paired(
            [r["score"] for r in groups[a]], [r["score"] for r in groups[b]]
        )
    return dict(summary=summary, motion=speeds, contrasts=contrasts)


def verify(folder, source):
    root = folder / ("study03-" + digest(Path(__file__))[:12])
    root.mkdir(exist_ok=True)
    world, p, _ = case()
    by_seed = defaultdict(dict)
    with source.open(encoding="utf-8-sig", newline="") as f:
        for q in csv.DictReader(f):
            k = key(q)
            seed = int(q["seed"])
            if k in by_seed[seed]:
                raise ValueError("duplicate study row")
            by_seed[seed][k] = q
    arms = set(by_seed[1000])
    if (
        set(by_seed) != set(range(1000, 1128))
        or len(arms) != 12
        or not set(REFERENCE) <= arms
    ):
        raise ValueError("incomplete study")
    spec = dict(
        csv=digest(source),
        profile=digest(PROFILE),
        code=digest(Path(__file__)),
        arms=sorted(arms),
    )
    sig = digest_obj(spec)
    groups = defaultdict(list)
    for seed, inputs in sorted(by_seed.items()):
        if set(inputs) != arms:
            raise ValueError("unmatched study conditions")
        out = root / f"{seed}.json"
        if not out.is_file():
            rows = [archived_game(inputs[k], world, p) for k in sorted(arms)]
            write_json(out, dict(contract=sig, rows=rows))
        data = json.loads(out.read_bytes())
        if (
            data["contract"] != sig
            or [r["arm"] for r in data["rows"]] != sorted(arms)
            or any(r["seed"] != seed for r in data["rows"])
        ):
            raise ValueError("stale external sweep")
        pair_prefix(data["rows"])
        for r in data["rows"]:
            groups[r["arm"]].append(r)
        if seed == 1000 or (seed + 1) % 8 == 0:
            print(seed, "verified", len(groups) * len(groups[REFERENCE[0]]), flush=True)
    report = compare_archive(groups)
    write_json(folder / "study03.json", dict(spec=spec, **report))
    print(report["motion"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--games", type=int, default=128)
    args = ap.parse_args()
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if args.archive:
        verify(args.folder, args.archive)
    else:
        prospective(args.folder, args.games)
