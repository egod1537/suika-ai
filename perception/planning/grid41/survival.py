"""Matched continuation experiment at the first full watermelon of material.

No trajectory, scenario or result here enters grid41 model selection. Each first
choice is re-planned on an actual board after the same observed opening.
"""

import argparse
import gzip
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.protocol import panel, read_protocol
from planning.parallel import bounded, workers
from planning.spatial.selected import desktop
from planning.spatial.stages import StageLedger
from planning.state import seed_for, validate_observation

from .collect import collect, path_for, replay, unpack
from .design import (
    BINS,
    FOLDER,
    HOLD,
    LIMIT,
    PROFILE,
    ROOT,
    allocation,
    identity,
    read,
    world,
)

PLAN = FOLDER / "survival41.json"
AREA = ROOT / "runtime/spatial/survival41"
SOURCE = ROOT / "scripts/survival41"
ARMS = ("base2", "life2", "gain16", "life16")
DEPTH = 16
GATE = 1024
CAP = 701
N = 192


def schedule():
    cfg = read(PLAN)
    if (
        cfg["id"] != "classic-life41-v1"
        or cfg["scheduler_enabled"]
        or cfg["games"] != N
        or tuple(cfg["profiles"]) != ARMS
        or cfg["start_mass"] != GATE
        or cfg["seed_domain"] != "classic-life41-mac-v1"
        or cfg["smoke"] != 41882
        or cfg["search"]
        != {
            "roots": BINS,
            "beam": 3,
            "next": 10,
            "futures": 5,
            "width": 3,
            "depth": DEPTH,
            "max_short": 71,
            "max_deep": CAP,
        }
    ):
        raise ValueError("invalid survival experiment plan")
    seeds = [seed_for(cfg["seed_domain"], i) for i in range(N)]
    old = {s for rows in allocation().values() for s in rows} | {41882, 103, 900}
    protocol = read_protocol()
    for tag, n in (
        ("val", 1),
        ("test", 1),
        ("sensor", 1),
        ("stage", 4),
        ("confirmation", 2),
    ):
        for rep in range(n):
            old.update(panel(protocol, tag, replicate=rep))
    for key in ("next_ties", "one_step_confirm", "vx03_followup"):
        q = read(FOLDER / (key + ".json"))
        old.update(seed_for(q["seed_domain"], i) for i in range(q["games"]))
    if min(seeds) < 1_000_000 or old.intersection(seeds) or len(set(seeds)) != N:
        raise ValueError("overlapping game streams")
    return seeds


def assignment(base, life):
    teacher = identity(base)
    paths = [
        Path(__file__),
        PLAN,
        SOURCE / "CMakeLists.txt",
        SOURCE / "main.cpp",
        SOURCE / "survival.hpp",
    ]
    pin = {
        "base": teacher,
        "life": digest(life),
        "files": {p.name: digest_obj(p.read_text(encoding="utf8")) for p in paths},
        "seeds": schedule(),
    }
    return teacher, digest_obj(pin)


def opening(rows):
    mass = 0
    for i, r in enumerate(rows):
        mass += 1 << r["current"]
        if mass >= GATE:
            return i + 1
    return len(rows)


def selection(row, arm):
    """Rebuild shortlist, ranking and exact probe count without game RNG."""
    if arm not in ARMS[1:]:
        raise ValueError("unexpected continuation")
    short = arm == "life2"
    v = row["one"]
    if len(v) != BINS or not np.isfinite(v).all():
        raise ValueError("invalid spatial evaluations")
    ranked = sorted(range(BINS), key=lambda a: -v[a])
    beam = []
    for a in ranked:
        if v[a] < -1e5 or len(beam) == 3:
            break
        if not beam or abs(v[a] - v[beam[-1]]) >= 1e-6:
            beam.append(a)
    routes = row["routes"]
    if (
        [r[0] for r in routes] != beam
        or row["predicted_end"] is not (not beam)
        or type(row["predicted_points"]) is not int
        or row["predicted_points"] < 0
    ):
        raise ValueError("wrong surviving beam")
    calls = BINS + 10 * len(routes)
    for first, second, safe, layout, survived, points in routes:
        if (
            any(type(k) is not int for k in (first, second, safe, *survived, *points))
            or second not in range(BINS)
            or safe not in range(11)
            or not math.isfinite(layout)
            or (layout > -1e5) != bool(safe)
            or len(survived) != 5
            or len(points) != 5
            or min(points) < 0
            or min(survived) < 1
            or max(survived) > DEPTH
            or any((n >= 2) != bool(safe) for n in survived)
            or (short or not safe)
            and (max(survived) > 2 or len(set(points)) != 1)
        ):
            raise ValueError("invalid rollout")
        if not short:
            calls += 3 * sum(min(n - 1, DEPTH - 2) for n in survived)
    if calls != row["calls"] or calls > (71 if short else CAP):
        raise ValueError("wrong simulation cost")

    def best(key):
        return max(routes, key=key)[0] if routes else ranked[0]

    def key(r):
        return r[2], r[3]

    choices = {
        "two": best(key),
        "life": -1 if short else best(lambda r: (sum(r[4]), r[4].count(DEPTH), key(r))),
        "gain": -1 if short else best(lambda r: (r[2] > 0, sum(r[5]), key(r))),
    }
    chosen = choices[{"life2": "two", "life16": "life", "gain16": "gain"}[arm]]
    if (
        any(row[k] != a for k, a in choices.items())
        or type(row["a"]) is not int
        or row["a"] != chosen
    ):
        raise ValueError("recomputed action differs")


def history(g, common, seed, arm):
    """Verify the actual transition, public offers, score and live milestone ledger."""
    n = opening(common["turns"])
    if arm == "base2":
        rows = common["turns"]
        seconds = g["seconds"]
        calls = sum(sum(r["calls"]) for r in rows)
    else:
        if (
            arm not in ARMS[1:]
            or g["policy"] != arm
            or g["opening"] != n
            or g["cap"] != CAP
            or not math.isfinite(g["seconds"])
            or g["seconds"] < 0
            or bool(g["turns"]) != (g["seconds"] > 0)
        ):
            raise ValueError("wrong continuation or timing")
        rows = common["turns"][:n] + g["turns"]
        seconds = g["seconds"]
        calls = sum(sum(r["calls"]) for r in rows[:n]) + sum(
            r["calls"] for r in g["turns"]
        )
        for r in g["turns"]:
            selection(r, arm)
    if (
        not 1 <= len(rows) <= LIMIT
        or g["seed"] != seed
        or common["seed"] != seed
        or g["hold"] != HOLD
        or g["bins"] != BINS
        or g["end"] not in ("danger_line", "max_turns")
    ):
        raise ValueError("invalid game")
    env, p = world()
    env.reset(seed)
    book = StageLedger()
    hashes = []
    gate = None
    actions, tokens = [], []
    late_calls = missed = wrong = change = decisive = 0
    stages = {f"after{k}": 0 for k in (1024, 1536, 2048)}
    for i, r in enumerate(rows):
        ob = validate_observation(env.observe(), p)
        cur, nxt = int(ob["global"][:5].argmax()), int(ob["global"][5:10].argmax())
        before = env.state_hash()
        if (
            (r["current"], r["next"], r["before"]) != (cur, nxt, before)
            or i
            and rows[i - 1]["next"] != cur
        ):
            raise ValueError("wrong public state")
        for mass in (1024, 1536, 2048):
            stages[f"after{mass}"] += int(book.total >= mass)
        if i >= n:
            if book.total < GATE:
                raise ValueError("early switch")
            late_calls += sum(r["calls"]) if arm == "base2" else r["calls"]
            if arm in ("gain16", "life16"):
                change += r["two"] != r["a"]
                decisive += r["life"] != r["gain"]
        hashes.append(before)
        tokens.append(cur)
        actions.append(r["a"])
        out = desktop(env, p, r["a"], HOLD)
        if (
            (r["score"], r["tick"]) != (out["score"], out["tick"])
            or env.is_finished() != (i + 1 == len(rows))
            or out["truncated"] != (g["end"] == "max_turns" and i + 1 == len(rows))
        ):
            raise ValueError("failed live replay")
        book.step(cur, out["events"], live=not env.is_finished())
        if i + 1 == n:
            gate = env.state_hash()
        missed += int(out["terminal"] and not r["predicted_end"])
        wrong += int(r["predicted_end"] != env.is_finished())
    if (
        book.points != g["score"]
        or g["final"] != env.state_hash()
        or gate is None
        or arm != "base2"
        and g["gate"] != gate
        or len(rows) - n != stages["after1024"]
    ):
        raise ValueError("wrong opening or final state")
    result = {
        "seed": seed,
        "arm": arm,
        "gate": gate,
        "opening": n,
        "drops": len(rows),
        "ticks": rows[-1]["tick"],
        "score": book.points,
        "censored": int(env.is_truncated()),
        "watermelon": int(bool(book.births)),
        "births": len(book.births),
        "clears": len(book.clears),
        "W_live": int("W" in book.eligible),
        "WM_live": int("WM" in book.eligible),
        "WW_live": int("WW" in book.eligible),
        "W_held": int("W" in book.held),
        "WM_held": int("WM" in book.held),
        **stages,
        "calls": calls,
        "late_calls": late_calls,
        "seconds": seconds,
        "missed": missed,
        "wrong": wrong,
        "changed": change,
        "different": decisive,
        "action_hash": digest_obj(actions),
        "final": g["final"],
    }
    return result, tokens, actions, hashes


def compare_arms(games, seed):
    base = games["base2"]
    replay(base, seed, 2)
    checked = {k: history(games[k], base, seed, k) for k in ARMS}
    longest = max((x[1] for x in checked.values()), key=len)
    start = checked["base2"][0]
    for r, tokens, actions, hashes in checked.values():
        n = r["opening"]
        if (
            tokens != longest[: len(tokens)]
            or r["gate"] != start["gate"]
            or actions[:n] != checked["base2"][2][:n]
            or hashes[:n] != checked["base2"][3][:n]
        ):
            raise ValueError("unmatched starting conditions")
    # Until policies diverge, their common first and second ply must match.
    # The two long arms must also see the same paths and pay identical cost.
    for a, b in (("life2", "life16"), ("life2", "gain16"), ("life16", "gain16")):
        left, right = games[a]["turns"], games[b]["turns"]
        for u, v in zip(left, right):
            if (
                any(u[k] != v[k] for k in ("before", "one", "two", "current", "next"))
                or [r[:4] for r in u["routes"]] != [r[:4] for r in v["routes"]]
                or a == "life16"
                and (u["routes"] != v["routes"] or u["calls"] != v["calls"])
            ):
                raise ValueError("different candidate trees on the same turn")
            if u["a"] != v["a"]:
                break
        else:
            if len(left) != len(right):
                raise ValueError("same actions but different continuation length")
    return [checked[k][0] for k in ARMS]


def record_path(folder, i, tag):
    return folder / tag / f"{i:04d}.json.gz"


def run(task):
    folder, i, seed, base, life, pin, sig, verify = task
    file = path_for(folder, "opening", i, 2)
    if not verify:
        collect((folder, "opening", i, 2, seed, base, pin))
    ref = unpack(file, pin)
    games = {"base2": ref}
    common = ref["turns"][: opening(ref["turns"])]
    prefix = json.dumps([r["a"] for r in common]).encode()
    stamp = digest_obj([sig, i, seed, digest(file)])
    for arm in ARMS[1:]:
        path = record_path(folder, i, arm)
        if path.exists() or verify:
            g = unpack(path, stamp)
        else:
            result = subprocess.run(
                [str(life), str(PROFILE), str(seed), arm],
                input=prefix,
                capture_output=True,
                timeout=2400,
                check=True,
            )
            g = json.loads(result.stdout)
            history(g, ref, seed, arm)
            payload = json.dumps(
                {"hash": digest_obj(g), "game": g, "signature": stamp},
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
            tmp = path.with_suffix(f".{os.getpid()}.part")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
            if path.exists():
                raise ValueError("concurrent continuation")
            tmp.replace(path)
        games[arm] = g
    return i, compare_arms(games, seed)


def execute(base, life, folder, n, *, verify=False):
    pin, sig = assignment(base, life)
    seeds = schedule()
    tasks = [(folder, i, s, base, life, pin, sig, verify) for i, s in enumerate(seeds)]
    data = {}
    t = time.monotonic()
    with workers(n, force=True) as pool:
        for i, rows in bounded(pool, run, tasks, n):
            data[i] = rows
            print(
                "verified" if verify else "matched",
                len(data),
                N,
                round(time.monotonic() - t),
                flush=True,
            )
    return sig, [dict(index=i, **r) for i in range(N) for r in data[i]]


def arguments(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("base", type=Path)
    ap.add_argument("life", type=Path)
    ap.add_argument("--folder", type=Path, default=AREA)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    return ap.parse_args()


if __name__ == "__main__":
    args = arguments(__doc__)
    execute(
        args.base.resolve(strict=True),
        args.life.resolve(strict=True),
        args.folder,
        args.workers,
    )
