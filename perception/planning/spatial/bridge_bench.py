"""VX03 paired development replays with no ID-based targeting or artificial NEXT."""

import argparse
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.state import seed_for

from .aim_bench import label
from .bridge import FIELDS, PLAN, SIDES, analyze, choose, read_rows, replies
from .drop_ancestry import trace
from .futures import CLASSIC, HOLD, new_world, step
from .interval_proposals import public_inputs
from .next_bench import read
from .supports import offsets


def branch_rows(w, p, one, two, xs, t, seed, choice, centers):
    root_hash = w.state_hash()
    snap = w.snapshot("exact")
    before = w.frame_state()["objects"]
    old = {r["id"] for r in before}
    d = choice["direction"]
    k = choice["preview"]
    for side, sign in zip(SIDES, (1, -1), strict=True):
        a = choice["mid"] + sign * d * choice["offset"]
        one.restore(snap)
        one.reseed_future(seed_for("vx03-hidden", seed, t))
        second, immediate, dead, cut, details = step(one, a)
        if cut:
            raise ValueError("first drop truncated")
        if not dead:
            inputs = public_inputs(one, second, p)
            if inputs[2] != k:
                raise ValueError("changed NEXT")
            anchor = [
                (xs[a], choice["berry"][1] + p.radii[1] + p.radii[0]),
                choice["berry"][:2],
                choice["grape"][:2],
            ][k]
            actions = replies(*inputs, anchor, p.radii, centers)
        # Identity is only used to label the proposals, after both decisions are fixed.
        berry, grape = (label(before, choice[name]) for name in ("berry", "grape"))
        after = one.frame_state()["objects"]
        trace(before, after, 0, details["merge_events"])
        found = [q["id"] for q in after if q["type"] == 0 and q["id"] not in old]
        if len(found) > 1:
            raise ValueError("ambiguous cherry")
        cherry = found[0] if found else -1
        targets = [cherry, berry, grape]
        positions = {obj["id"]: obj["x"] for obj in after}
        ordered = False
        if all(z in positions for z in targets):
            x, u, v = (positions[j] for j in targets)
            ordered = d * (u - x) > 0 and d * (v - u) > 0
        base = dict(
            panel="fixed16",
            seed=seed,
            turn=t,
            preview=k,
            gap=choice["gap"],
            direction=d,
            mid=choice["mid"],
            offset=choice["offset"],
            side=side,
            action=a,
            first_points=immediate,
            first_dead=int(dead),
            cherry_alive=int(bool(found)),
            ordered=int(ordered),
        )
        if dead:
            yield dict(
                **base, reply=-1, hits=0, reaches=0, strict=0, points=immediate, live=0
            )
            continue
        next_state = one.snapshot("exact")
        for b in actions:
            two.restore(next_state)
            _, gain, end, truncated, meta = step(two, b)
            if truncated:
                raise ValueError("reply truncated")
            chain, _ = trace(
                after, two.frame_state()["objects"], k, meta["merge_events"]
            )
            expected = targets[k:]
            yield dict(
                **base,
                reply=b,
                hits=int(chain[:1] == expected[:1]),
                reaches=int(len(chain) >= len(expected)),
                strict=int(chain[: len(expected)] == expected),
                points=immediate + gain,
                live=int(not end),
            )
    if w.state_hash() != root_hash:
        raise ValueError("root changed")


def replay(w, p, one, two, g, centers):
    if g["mode"] != "fixed16" or g["termination_reason"] != "gameover" or HOLD != 16:
        raise ValueError("wrong timing")
    ob, _ = w.reset(g["seed"])
    rows = []
    for t, row in enumerate(g["trace"], 1):
        if row["waits"] or int(ob["global"][: p.S].argmax()) != row["token"]:
            raise ValueError("changed input history")
        if not rows and t >= 40 and row["token"] == 0:
            preview = int(ob["global"][p.S : 2 * p.S].argmax())
            inputs = public_inputs(w, ob, p)
            choice = choose(*inputs, preview, p.radii)
            if choice:
                rows = list(
                    branch_rows(
                        w, p, one, two, inputs[1], t, g["seed"], choice, centers
                    )
                )
        ob, _, end, cut, meta = step(w, row["action"])
        if (
            cut
            or end != (t == len(g["trace"]))
            or t != meta["turn"]
            or meta["total_physics_ticks"] != row["ticks"]
            or w.score != row["score"]
        ):
            raise ValueError("trajectory changed")
    if t != g["drops"] or g["score"] != w.score:
        raise ValueError("different final result")
    return rows


def report(out, rows, width, tag):
    result = analyze(rows, width)
    f = out / f"vx03-{tag}.csv"
    export(f, table(FIELDS, rows))
    result.update(width=width, sha256=digest(f))
    for group, q in sorted(result["groups"].items()):
        print(
            group,
            q["n"],
            [(q["total"][s]["strict"], q["total"][s]["center_strict"]) for s in SIDES],
            q["outside_minus_toward"]["best"],
            flush=True,
        )
    return result


def run(folder, archive, out):
    cfg = read(PLAN)
    if (
        cfg["scheduler_enabled"]
        or tuple(cfg["positions"]) != SIDES
        or cfg["offset"] != 0.8
    ):
        raise ValueError("changed protocol")
    prev = report(out, read_rows(archive), 64, "study")
    if prev["groups"]["all"]["n"] != 209:
        raise ValueError("unexpected initial study")
    w, p = new_world()
    one, _ = new_world()
    two, _ = new_world()
    centers = offsets(CLASSIC)
    contract = read(folder / "motion-probe-128.json")["contract"]
    rows = []
    seeds = set()
    excluded = []
    for i in range(128):
        batch = read(folder / "motion-v2" / f"{i:03}.json")
        g = batch["games"][0]
        if batch["contract"] != contract or g["seed"] in seeds:
            raise ValueError("unmatched source")
        seeds.add(g["seed"])
        data = replay(w, p, one, two, g, centers)
        if not data:
            excluded.append(i)
        rows.extend(data)
        if (i + 1) % 16 == 0:
            print(i + 1, len(rows), flush=True)
    result = report(out, rows, 512, "fixed16")
    result.update(profile=p.config_hash, contract=contract, excluded=excluded)
    export(
        out / "vx03.json",
        dict(
            id="VX03",
            plan=digest_obj(cfg),
            source=digest(archive),
            previous=prev,
            current=result,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    run(args.folder, args.archive, args.out)
