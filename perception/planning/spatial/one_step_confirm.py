"""Sealed natural-game comparison on 64 assigned starts. No score output."""

import argparse
import time
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC, FOLDER
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.fruit_ledger import current_type
from planning.long_horizon.protocol import panel, read_protocol
from planning.parallel import bounded, workers
from planning.state import same, seed_for

from .compare_next import matches
from .futures import HOLD, new_world, step
from .next_bench import read
from .next_search import (
    DEFAULT,
    WIDTH,
    potential,
    proposals,
    rank,
    survivors,
    tail_values,
)

PLAN = FOLDER / "one_step_confirm.json"
RUN = "one-step-confirm-v1"
N = 64
LIMIT = 200000
ARMS = ("one0", "tie", "one1")


def design(folder):
    cfg = read(PLAN)
    ref = Path(__file__).resolve().parents[3] / "docs/research/v01/one-step-games.csv"
    if (
        cfg["id"] != RUN
        or cfg["scheduler_enabled"]
        or tuple(cfg["arms"]) != ARMS
        or cfg["games"] != N
        or digest(ref) != cfg["reference_rows_sha256"]
        or cfg["profile"]
        != {
            "bins": 512,
            "width": WIDTH,
            "hold": HOLD,
            "hz": 50,
            "potential_scale": DEFAULT.potential_scale,
            "drop_limit": LIMIT,
        }
    ):
        raise ValueError("different 16-bin comparison")
    seeds = [seed_for(cfg["seed_domain"], i) for i in range(N)]
    other = {r["episode_seed"] for r in read(folder / "snapshots.json")}
    for name in ("vx03_followup", "next_ties"):
        c = read(FOLDER / (name + ".json"))
        other.update(seed_for(c["seed_domain"], i) for i in range(c["games"]))
    for name, num in (("spatial-search-game-v1", 8), ("spatial-motion-probe-v1", 128)):
        other.update(seed_for(name, i) for i in range(num))
    protocol = read_protocol()
    for name, num in (
        ("val", 1),
        ("test", 1),
        ("sensor", 1),
        ("confirmation", 2),
        ("stage", 4),
    ):
        for j in range(num):
            other.update(panel(protocol, name, replicate=j))
    if len(set(seeds)) != N or other.intersection(seeds):
        raise ValueError("not independent of previous panels")
    code = {
        n: digest(Path(__file__).with_name(n + ".py"))
        for n in (
            "one_step_confirm",
            "one_step_games",
            "next_search",
            "search",
            "batch",
            "futures",
            "config",
        )
    }
    signature = digest_obj([cfg, code, digest(CLASSIC)])
    return [(folder, signature, i, s, cfg["plan_domain"]) for i, s in enumerate(seeds)]


def choices(node):
    """Return indices in the common proposal order. Stable maximum within live bins."""
    actions, raw, end = node["actions"], node["raw"], node["end"]
    if (
        len(set(actions)) != len(actions)
        or len(actions) != WIDTH
        or any(a not in range(512) for a in actions)
        or any(len(node[k]) != WIDTH for k in ("raw", "end", "tail"))
        or any(type(x) is not bool for x in end)
        or any(type(x) is not int or x < 0 for x in raw)
        or not np.isfinite([*node["tail"], node["start"]]).all()
    ):
        raise ValueError("invalid single-drop probes")
    zero = rank(raw, end, np.zeros(WIDTH), 0, 0)
    full = rank(
        raw, end, np.asarray(node["tail"]), node["start"], DEFAULT.potential_scale
    )
    first = survivors(zero, end, actions, 1)[0]
    best = survivors(full, end, actions, 1)[0]
    tied = max(
        (k for k in range(WIDTH) if end[k] == end[first] and raw[k] == raw[first]),
        key=lambda k: full[k],
    )
    if (
        end[first] != end[best]
        or raw[first] < raw[best]
        or raw[best] == raw[first]
        and tied != best
    ):
        raise ValueError("order no longer respects the survival control")
    return {"one0": first, "tie": tied, "one1": best}


def probe(env, branch, p, plan):
    """Use the same simulator stream, positions and potential as the archived search."""
    t = time.perf_counter()
    root = env.state_hash()
    ob = env.observe()
    line = env.frame_state()["danger_line"]
    start = float(potential(ob, p, line, DEFAULT))
    actions = proposals(env, ob, p, WIDTH, plan)
    snapshot = env.snapshot("exact")
    boards, raw, end = [], [], []
    ticks = 0
    for a in actions:
        branch.restore(snapshot)
        branch.reseed_future(seed_for("spatial-chance", plan))
        after, r, term, cut, info = step(branch, a)
        boards.append(after)
        raw.append(r)
        end.append(bool(term or cut))
        ticks += info["physics_ticks"]
    tail = tail_values(boards, p, line, 1, DEFAULT)
    node = {
        "root": root,
        "token": current_type(ob, p),
        "actions": actions,
        "raw": raw,
        "end": end,
        "tail": tail.tolist(),
        "start": start,
        "ticks": ticks,
        "plan": plan,
    }
    node["choices"] = choices(node)
    node["elapsed"] = time.perf_counter() - t
    if not same(ob, env.observe()) or root != env.state_hash():
        raise ValueError("probe altered live trajectory")
    return node


def prefix(game):
    return (game["path"][-1], game["actions"][-1]) if game["path"] else (None, None)


def play(sig, i, seed, domain):
    t = time.perf_counter()
    branch, p = new_world()
    if p.actions != 512 or p.hz != 50 or p.config_hash != digest(CLASSIC):
        raise ValueError("different physics")
    worlds = {name: new_world()[0] for name in ARMS}
    games = {}
    for name, world in worlds.items():
        world.reset(seed)
        games[name] = {
            "arm": name,
            "seed": seed,
            "episode": i,
            "path": [],
            "ticks": 0,
            "actions": [],
            "tokens": [],
            "scores": [],
            "score": 0,
            "drops": 0,
            "top": False,
            "clears": 0,
            "terminal": False,
            "censored": False,
        }
    nodes = []
    for turn in range(1, LIMIT + 1):
        shared = {}
        plan = seed_for(domain, i, turn - 1)
        for name, world in worlds.items():
            g = games[name]
            if g["terminal"] or g["censored"]:
                continue
            key = prefix(g)
            if key not in shared:
                shared[key] = len(nodes)
                nodes.append(probe(world, branch, p, plan))
            index = shared[key]
            node = nodes[index]
            if world.state_hash() != node["root"]:
                raise ValueError("nonidentical prefix")
            j = node["choices"][name]
            a = node["actions"][j]
            _, gain, term, cut, info = step(world, a)
            if (
                int(term) + int(cut) > 1
                or node["raw"][j] != gain
                or node["end"][j] != bool(term or cut)
                or info["turn"] != turn
                or info["score"] != g["score"] + gain
            ):
                raise ValueError("probe and real move differ")
            g["path"].append(index)
            g["actions"].append(a)
            g["tokens"].append(node["token"])
            g["scores"].append(world.score)
            g["score"] = world.score
            g["ticks"] += info["physics_ticks"]
            g["drops"] = turn
            g["terminal"] = bool(term)
            g["censored"] = bool(cut or (turn == LIMIT and not term))
            for e in info["merge_events"]:
                g["top"] |= e["result_type"] == p.K - 1
                g["clears"] += int(is_double(e, p))
        if all(g["terminal"] or g["censored"] for g in games.values()):
            break
    return {
        "signature": sig,
        "episode": i,
        "seed": seed,
        "nodes": nodes,
        "arms": games,
        "elapsed": time.perf_counter() - t,
    }


def validate(record, sig, i, seed, domain):
    games = record["arms"]
    if (
        set(games) != set(ARMS)
        or record["episode"] != i
        or record["seed"] != seed
        or record["signature"] != sig
        or record["elapsed"] <= 0
    ):
        raise ValueError("changed game assignment")
    matches([g["tokens"] for g in games.values()])
    nodes = record["nodes"]
    for node in nodes:
        if (
            choices(node) != node["choices"]
            or node["ticks"] < WIDTH
            or node["elapsed"] <= 0
            or not node["root"]
            or node["token"] not in range(5)
        ):
            raise ValueError("changed probe result")
    shared = {}
    for name, g in games.items():
        n = g["drops"]
        if (
            (name, i, seed) != (g["arm"], g["episode"], g["seed"])
            or not 0 < n <= LIMIT
            or any(len(g[k]) != n for k in ("scores", "tokens", "actions", "path"))
            or g["terminal"] == g["censored"]
            or g["score"] != g["scores"][-1]
        ):
            raise ValueError("partial trajectory")
        key = (None, None)
        prior = 0
        for t, v in enumerate(g["path"]):
            if v not in range(len(nodes)) or shared.setdefault(key, v) != v:
                raise ValueError("different probe on a shared board")
            node = nodes[v]
            choice = node["choices"][name]
            if (
                node["plan"] != seed_for(domain, i, t)
                or g["actions"][t] != node["actions"][choice]
                or g["tokens"][t] != node["token"]
                or g["scores"][t] - prior != node["raw"][choice]
                or node["end"][choice]
                and t < n - 1
                or t == n - 1
                and not node["end"][choice]
                and (g["terminal"] or n != LIMIT)
            ):
                raise ValueError("invalid played decision")
            key = (v, g["actions"][t])
            prior = g["scores"][t]
    if len(shared) != len(nodes) or set(shared.values()) != set(range(len(nodes))):
        raise ValueError("unexpected or missing simulation")


def receive(task, *, create=False):
    folder, *args = task
    dest = folder / RUN / f"{args[1]:03d}.json"
    if not dest.is_file():
        if not create:
            raise ValueError("all assigned games must finish")
        record = play(*args)
        validate(record, *args)
        write_json(dest, {"record": record, "sha": digest_obj(record)})
    payload = read(dest)
    if digest_obj(payload["record"]) != payload["sha"]:
        raise ValueError("changed receipt")
    validate(payload["record"], *args)
    return payload["record"]


def run(task):
    return receive(task, create=True)["episode"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    tasks = design(args.folder)
    (args.folder / RUN).mkdir(exist_ok=True)
    with workers(args.workers, force=True) as pool:
        for count, _ in enumerate(bounded(pool, run, tasks, args.workers), 1):
            print(count, N, flush=True)
