"""Development-only matched probes where same and one-tier-higher intervals meet.

Use the first qualifying fixed-16 PPO observation from drop 100 onwards, one
per game. Select the pair from visible centers alone. For each position take
one drop and seven uniformly spaced, shared replies, without re-ranking a
policy. The seven-reply maximum is a local opportunity, not a game score.
"""

import argparse
import csv
from collections import defaultdict
from math import hypot
from pathlib import Path

import numpy as np

from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import paired
from planning.state import seed_for

from .drop_ancestry import trace
from .futures import new_world, step
from .interval_proposals import intervals, public_inputs, surface
from .next_bench import read

PROBES = ("k_center", "k_edge", "plus_edge", "plus_center")
PAIRS = dict(
    centers=("k_center", "plus_center"),
    edges=("k_edge", "plus_edge"),
    keep_k=("k_center", "k_edge"),
    across=("k_center", "plus_edge"),
)


def locations(legal, xs, k, objects, radii):
    if not np.array_equal(legal, np.arange(len(xs))) or len(xs) not in (512, 64):
        raise ValueError("full public grid required")
    ids, kinds = surface(xs, k, radii, objects)
    # The same minimum share of the grid as three slots in a 64-bin experiment.
    minimum = 3 * len(xs) // 64
    spans = intervals(legal, ids)
    options = []
    for (a, b), (c, d) in zip(spans, spans[1:]):
        if b != c or min(b - a, d - c) < minimum or {kinds[a], kinds[b]} != {k, k + 1}:
            continue
        parts = [((a + b - 1) // 2, b - 1, b - a), ((b + d - 1) // 2, b, d - b)]
        if kinds[a] != k:
            parts.reverse()
        u, v = parts
        x, y, _ = objects[ids[u[1]]]
        X, Y, _ = objects[ids[v[1]]]
        gap = max(0.0, hypot(X - x, Y - y) - radii[k] - radii[k + 1])
        options.append((gap, b, u, v, (X, Y)))
    if not options:
        return None
    gap, _, u, v, other = min(options)
    actions = dict(zip(PROBES, (u[0], u[1], v[1], v[0]), strict=True))
    return dict(gap=gap, k_width=u[2], plus_width=v[2], actions=actions, other=other)


def probe(env, p, branch, seed, turn, ob, spot):
    before = env.frame_state()["objects"]
    k = int(ob["global"][: p.S].argmax())
    nxt = int(ob["global"][p.S : 2 * p.S].argmax())
    # Resolve a logged label only after all four public choices have been fixed.
    x, y = spot["other"]
    candidates = [
        q["id"]
        for q in before
        if q["type"] == k + 1 and hypot(q["x"] - x, q["y"] - y) < 1e-5
    ]
    if len(candidates) != 1:
        raise ValueError("ambiguous label")
    prior = env.state_hash()
    snap = env.snapshot("exact")
    calls = np.linspace(0, p.actions - 1, 7).round().astype(int).tolist()
    trials = {}
    for name, a in spot["actions"].items():
        branch.restore(snap)
        branch.reseed_future(seed_for("paired-edge-probes", seed, turn))
        child, g, dead, cut, info = step(branch, a)
        if cut:
            raise ValueError("unexpected first-drop censoring")
        partners, own = trace(
            before, branch.frame_state()["objects"], k, info["merge_events"]
        )
        gains = []
        if not dead:
            if int(child["global"][: p.S].argmax()) != nxt:
                raise ValueError("public preview changed")
            state = branch.snapshot("exact")
            for b in calls:
                branch.restore(state)
                _, extra, end, cut, _ = step(branch, b)
                if cut:
                    raise ValueError("unexpected NEXT censoring")
                if not end:
                    gains.append(g + extra)
        trials[name] = dict(
            action=a,
            gain=g,
            chain=len(partners),
            own=own,
            dead=bool(dead),
            second_target=len(partners) >= 2 and partners[1] == candidates[0],
            next_count=0 if dead else len(calls),
            next_live=len(gains),
            next_best=max(gains, default=None),
        )
    if env.state_hash() != prior:
        raise ValueError("root mutation")
    return dict(
        seed=seed,
        turn=turn,
        k=k,
        preview=nxt,
        hash=prior,
        gap=spot["gap"],
        k_width=spot["k_width"],
        plus_width=spot["plus_width"],
        trials=trials,
    )


def audit_game(env, p, branch, g):
    if g["mode"] != "fixed16" or g["termination_reason"] != "gameover":
        raise ValueError("only the fixed-16 archive")
    ob, _ = env.reset(g["seed"])
    result = None
    for i, q in enumerate(g["trace"], 1):
        if q["waits"] or q["token"] != int(ob["global"][: p.S].argmax()):
            raise ValueError("unexpected timing or fruit")
        if result is None and i >= 100:
            loc = locations(*public_inputs(env, ob, p), p.radii)
            if loc is not None:
                result = probe(env, p, branch, g["seed"], i, ob, loc)
        ob, _, ended, cut, info = step(env, q["action"])
        if (
            cut
            or ended != (i == len(g["trace"]))
            or info["total_physics_ticks"] != q["ticks"]
            or env.score != q["score"]
            or info["turn"] != i
        ):
            raise ValueError("replay drift")
    if g["score"] != env.score or g["drops"] != len(g["trace"]):
        raise ValueError("changed archived game")
    return result


def compare(a, b):
    common = [
        (u, v) for u, v in zip(a, b, strict=True) if u is not None and v is not None
    ]
    return dict(
        both=len(common),
        a_only=sum(u is not None and v is None for u, v in zip(a, b, strict=True)),
        b_only=sum(v is not None and u is None for u, v in zip(a, b, strict=True)),
        neither=sum(u is None and v is None for u, v in zip(a, b, strict=True)),
        control=float(np.mean([u for u, _ in common])) if common else None,
        alternative=float(np.mean([v for _, v in common])) if common else None,
        paired=paired(*zip(*common, strict=True)) if common else None,
    )


def summarize(rows):
    if (
        not rows
        or len({r["seed"] for r in rows}) != len(rows)
        or any(
            set(r["trials"]) != set(PROBES)
            or len({q["action"] for q in r["trials"].values()}) != 4
            or any(
                q["next_count"] != (0 if q["dead"] else 7)
                or not 0 <= q["next_live"] <= q["next_count"]
                or (q["next_best"] is None) != (q["next_live"] == 0)
                for q in r["trials"].values()
            )
            for r in rows
        )
    ):
        raise ValueError("unmatched edge trial")
    probes = {}
    for name in PROBES:
        games = [r["trials"][name] for r in rows]
        probes[name] = dict(
            multi=sum(q["chain"] >= 2 for q in games),
            partner=sum(q["second_target"] for q in games),
            live=sum(not q["dead"] for q in games),
            second_live=sum(bool(q["next_live"]) for q in games),
            mean=float(np.mean([q["gain"] for q in games])),
        )
    effects = {}
    for name in ("k", "plus"):
        effects[name] = paired(
            *[
                [r["trials"][name + "_" + target]["gain"] for r in rows]
                for target in ("center", "edge")
            ]
        )
    combined = {}
    for field in ("gain", "next_best"):

        def best(row, pair):
            return max(
                (
                    q[field]
                    for k in pair
                    if not (q := row["trials"][k])["dead"] and q[field] is not None
                ),
                default=None,
            )

        observed = {k: [best(r, pair) for r in rows] for k, pair in PAIRS.items()}
        combined[field] = {
            k: compare(observed["centers"], v)
            for k, v in observed.items()
            if k != "centers"
        }
    return dict(
        n=len(rows),
        median_turn=float(np.median([q["turn"] for q in rows])),
        probes=probes,
        effects=effects,
        pairs=combined,
    )


def existing(path):
    saved = defaultdict(dict)
    turns = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            if (
                turns.setdefault(seed, int(r["turn"])) != int(r["turn"])
                or r["probe"] in saved[seed]
            ):
                raise ValueError("duplicate edge trial")
            saved[seed][r["probe"]] = {
                k: int(r[k])
                for k in (
                    "action",
                    "gain",
                    "chain",
                    "dead",
                    "second_target",
                    "next_count",
                    "next_live",
                )
            } | dict(next_best=int(r["next_best"]) if int(r["next_live"]) else None)
    if set(saved) != set(range(126000, 126128)):
        raise ValueError("different 64-bin panel")
    return summarize([dict(seed=k, turn=turns[k], trials=d) for k, d in saved.items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = ap.parse_args()
    folder = args.folder
    if args.csv:
        report = existing(args.csv)
        write_json(
            folder / "paired-edge-64.json", dict(source=digest(args.csv), report=report)
        )
    else:
        contract = read(folder / "motion-probe-128.json")["contract"]
        env, p = new_world()
        branch, _ = new_world()
        selected = []
        skipped = []
        for i in range(128):
            batch = read(folder / "motion-v2" / f"{i:03}.json")
            if batch["contract"] != contract:
                raise ValueError("motion contract")
            game = batch["games"][0]
            item = audit_game(env, p, branch, game)
            if item:
                selected.append(item)
            else:
                skipped.append(game["seed"])
            if (i + 1) % 16 == 0:
                print(i + 1, len(selected), flush=True)
        if len(set(skipped) | {r["seed"] for r in selected}) != 128:
            raise ValueError("duplicate seed")
        report = summarize(selected)
        write_json(
            folder / "paired-edge-512.json",
            dict(
                contract=contract,
                profile=p.config_hash,
                excluded=skipped,
                report=report,
                selected=selected,
            ),
        )
    print(
        report["n"],
        report["probes"],
        report["pairs"]["next_best"]["keep_k"],
        flush=True,
    )


if __name__ == "__main__":
    main()
