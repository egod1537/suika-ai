"""Retrospective feasibility at the last actual decision of four-ply training games.

A branch receives public releases through the current token and NEXT. It gets
neither the play seed nor a privileged physics snapshot. Rebuild every earlier
release in order so motion and contact history are retained in the solver.
"""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.public_records import export, table
from planning.spatial.motion import act

from .collect import path_for, unpack, validate_row
from .design import BINS, DATA, HOLD, PROFILE, PUBLIC, allocation, identity, read, world
from .release_fit import rows

N = 128
DOMAIN = tuple(range(BINS))
DUMMY_SEEDS = (0, 41882)
THRESHOLD = -100000


def sequence():
    """Visit central and boundary actions first, then fill the widest gaps."""
    out = [20, 0, 40]
    while len(out) < BINS:
        out.append(max(DOMAIN, key=lambda a: min(abs(a - x) for x in out)))
    return tuple(out)


def plan_replies(live, deep, one):
    """Always test the cached best replies first. Search the rest by rounds."""
    known = {}
    for first, second, _, _ in sorted(deep, key=lambda q: -q[3]):
        if first in live:
            known[first] = second
            yield first, second, True
    ranked = sorted(live, key=lambda a: -one[a])
    for b in sequence():
        for a in ranked:
            if known.get(a) != b:
                yield a, b, False


def reference(game):
    """Recheck the original receipt. No simulator or seed is passed to the branch."""
    env, _ = world()
    env.reset(game["seed"])
    last = game["turns"][-1]
    if game["end"] != "danger_line" or game["hold"] != HOLD or game["depth"] != 4:
        raise ValueError("require completed 4-ply training games")
    for i, r in enumerate(game["turns"]):
        scene = env.frame_state()
        if (
            r["before"] != env.state_hash()
            or scene["current_token"] != r["current"]
            or scene["next_token"] != r["next"]
            or env.is_finished()
        ):
            raise ValueError("wrong public queue or state")
        _, _, lost, cut, info = act(env, drop_bin=r["a"], hold_ticks=HOLD)
        if (info["score"], info["total_physics_ticks"], lost, cut) != (
            r["score"],
            r["tick"],
            i + 1 == len(game["turns"]),
            False,
        ):
            raise ValueError("wrong original outcome")
    if env.state_hash() != game["final"] or env.score != game["score"]:
        raise ValueError("different final state")
    validate_row(last, 4)
    return scene


class PublicReplay:
    def __init__(self, profile, actions, tokens, scene):
        from merge_sim import Simulator

        if (
            len(actions) + 2 != len(tokens)
            or any(type(k) is not int or k not in range(5) for k in tokens)
            or any(type(a) is not int or a not in DOMAIN for a in actions)
            or tuple(tokens[-2:]) != (scene["current_token"], scene["next_token"])
            or len(actions) != scene["turn"]
        ):
            raise ValueError("only history, current and NEXT are available")
        cfg = read(PROFILE)
        if cfg.get("public_opening_tokens") or cfg["action_bins"] != BINS:
            raise ValueError("invalid Classic opening")
        profile.write_text(
            json.dumps(cfg | {"public_opening_tokens": tokens}), encoding="utf8"
        )
        self.env = Simulator(str(profile))
        self.scene = scene
        self.actions = tuple(actions)
        self.count = 0

    def first(self, a, dummy=0):
        if a not in DOMAIN or dummy not in DUMMY_SEEDS:
            raise ValueError("bad replay inputs")
        self.env.reset(dummy)
        self.count += 1
        for old in self.actions:
            _, _, lost, cut, _ = act(self.env, drop_bin=old, hold_ticks=HOLD)
            if lost or cut:
                raise ValueError("public history ended early")
        if self.env.frame_state() != self.scene:
            raise ValueError("contact or pose history not reproduced")
        return self.step(a)

    def step(self, a):
        # Do not observe the queue after the root. The second fruit was already
        # visible at the root. Any subsequent random previews are irrelevant.
        if a not in DOMAIN or self.env.is_finished():
            raise ValueError("invalid trial")
        _, _, lost, cut, info = act(self.env, drop_bin=a, hold_ticks=HOLD)
        if cut or lost != self.env.is_finished():
            raise ValueError("unexpected censoring")
        return not lost, info["score"], info["total_physics_ticks"]


def examine(game, profile):
    scene = reference(game)
    turns = game["turns"]
    last = turns[-1]
    prefix = [q["a"] for q in turns[:-1]]
    tokens = [q["current"] for q in turns] + [last["next"]]
    sim = PublicReplay(profile, prefix, tokens, scene)
    outcomes = {}
    for a in DOMAIN:
        outcomes[a] = sim.first(a)
    lost = (False, last["score"], last["tick"])
    if outcomes[last["a"]] != lost or sim.first(last["a"], 41882) != lost:
        raise ValueError("public history did not reproduce original death")
    live = {a for a, q in outcomes.items() if q[0]}
    deep = last["deep"]
    predicted = {a for a in DOMAIN if last["one"][a] > THRESHOLD}
    beam = {r[0] for r in deep}
    safe = [q[0] for q in deep if q[2] > THRESHOLD]
    witness = None
    checked = saved = 0
    for a, b, cached in plan_replies(live, deep, last["one"]):
        if witness and not cached:
            break
        if sim.first(a) != outcomes[a]:
            raise ValueError("first action drift")
        follow = sim.step(b)
        checked += 1
        if follow[0]:
            saved += int(cached)
            if not witness or (cached and a in safe and witness[0] not in safe):
                witness = (a, b, follow)
    if witness is not None:
        a, b, result = witness
        if sim.first(a, 41882) != outcomes[a] or sim.step(b) != result:
            raise ValueError("witness depends on dummy seed")
    if witness is None and checked != BINS * len(live):
        raise ValueError("incomplete impossibility check")
    return {
        "drops": len(turns),
        "mass": sum(1 << q for q in tokens[:-2]),
        "action": last["a"],
        "score": game["score"],
        "missed": int(not last["predicted_end"]),
        "predicted": len(predicted),
        "survived": len(live),
        "overlap": len(predicted & live),
        "beam": len(beam),
        "beam_live": len(beam & live),
        "saved_pairs": saved,
        "next_trials": checked,
        "witness_a": -1 if not witness else witness[0],
        "witness_b": -1 if not witness else witness[1],
        "anticipated": int(bool(saved) and witness[0] in safe),
        "prefix_replays": sim.count,
    }


def signature(exe):
    teacher = identity(exe)
    return teacher, digest_obj([teacher, Path(__file__).read_text(encoding="utf8")])


def run(folder, exe, start):
    if start not in (0, N, 2 * N):
        raise ValueError("unknown training cohort")
    seeds = allocation()["train"]
    teacher, pin = signature(exe)
    result = []
    total = 0
    area = folder / "last-drop-audit"
    area.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as d:
        for i in range(start, start + N):
            src = path_for(folder, "train", i, 4)
            path = area / f"{i:04d}.json"
            old = digest_obj([pin, digest(src), i, seeds[i]])
            if not path.is_file():
                game = unpack(src, teacher)
                if game["seed"] != seeds[i]:
                    raise ValueError("incorrect training game")
                t = time.monotonic()
                row = examine(game, Path(d) / "visible.json")
                row.update(index=i, seed=seeds[i], seconds=time.monotonic() - t)
                tmp = path.with_suffix(f".{os.getpid()}.part")
                write_json(tmp, {"source": old, "row": row, "hash": digest_obj(row)})
                if path.exists():
                    raise ValueError("duplicate writer")
                tmp.replace(path)
            item = read(path)
            if item["source"] != old or item["hash"] != digest_obj(item["row"]):
                raise ValueError("stale replay labels")
            result.append(item["row"])
            total += result[-1]["seconds"]
            print("training losses", len(result), N, round(total), flush=True)
    return pin, result


def summarize(data, start):
    n = len(data)
    if n not in (N, 2 * N, 3 * N) or start + n > 3 * N or start not in (0, N, 2 * N):
        raise ValueError("incomplete training sample")
    seeds = allocation()["train"]
    keys = ("dead", "one_only", "another_pair", "saved_warned", "saved_safe")
    counts = Counter()
    missed = Counter()
    seconds = 0
    for i, q in enumerate(data, start):
        r = {k: int(v) for k, v in q.items() if k != "seconds"}
        t = float(q["seconds"])
        a, b = r["witness_a"], r["witness_b"]
        kept = r["saved_pairs"]
        exists = a >= 0
        if (
            (i, seeds[i]) != (r["index"], r["seed"])
            or r["action"] not in DOMAIN
            or not 0 < t < 1e6
            or r["drops"] < 1
            or r["mass"] < 0
            or r["missed"] != int(bool(r["predicted"]))
            or bool(r["beam"]) != bool(r["missed"])
            or not 0 <= r["survived"] < BINS
            or not 0 <= r["predicted"] <= BINS
            or not 0 <= r["overlap"] <= min(r["survived"], r["predicted"] - r["missed"])
            or r["predicted"] + r["survived"] - r["overlap"] > BINS
            or not 0 <= r["beam"] <= min(3, r["predicted"])
            or not 0
            <= kept
            <= r["beam_live"]
            <= min(r["overlap"], r["beam"] - r["missed"])
            or r["anticipated"] not in (0, 1)
            or r["anticipated"] > kept
            or not r["beam_live"] <= r["next_trials"] <= BINS * r["survived"]
            or exists
            and (
                a not in DOMAIN
                or b not in DOMAIN
                or a == r["action"]
                or not r["next_trials"]
            )
            or not exists
            and (kept or (a, b) != (-1, -1) or r["next_trials"] != BINS * r["survived"])
            or r["prefix_replays"] != BINS + 1 + r["next_trials"] + exists
        ):
            raise ValueError("invalid terminal alternatives")
        category = (
            "dead"
            if not r["survived"]
            else "one_only"
            if not exists
            else "another_pair"
            if not kept
            else "saved_safe"
            if r["anticipated"]
            else "saved_warned"
        )
        counts[category] += 1
        missed[category] += r["missed"]
        seconds += t
        for name in (
            "missed",
            "predicted",
            "survived",
            "overlap",
            "next_trials",
            "prefix_replays",
        ):
            counts[name] += r[name]
        counts["has_predicted_survivor"] += int(bool(r["overlap"]))
        counts["has_live_beam"] += int(bool(r["beam_live"]))
    return {
        "n": n,
        "seconds": seconds,
        "all": {k: counts[k] for k in keys},
        "missed": {k: missed[k] for k in keys},
        "predictor_missed": counts["missed"],
        "one_survivor": n - counts["dead"],
        "two_survivor": n - counts["dead"] - counts["one_only"],
        "has_predicted_survivor": counts["has_predicted_survivor"],
        "has_live_beam": counts["has_live_beam"],
        "predicted_live": counts["predicted"],
        "actual_live": counts["survived"],
        "true_live": counts["overlap"],
        "first_trials": n * BINS,
        "next_trials": counts["next_trials"],
        "prefix_replays": counts["prefix_replays"],
    }


def combined(data):
    if len(data) != 3 * N:
        raise ValueError("require entire training split")
    return {
        "initial": summarize(data[:N], 0),
        "remaining": summarize(data[N:], N),
        "pooled": summarize(data, 0),
    }


def publish(folder, exe):
    for i in range(N * 3):
        if not (folder / "last-drop-audit" / f"{i:04d}.json").exists():
            raise ValueError("missing cohort")
    records = [r for start in (0, N, 2 * N) for r in run(folder, exe, start)[1]]
    summary = combined(records)
    target = PUBLIC / "grid41-rescue.csv"
    export(target, table(tuple(records[0]), records))
    if combined(rows(target)) != summary:
        raise ValueError("changed report")
    export(
        target.with_suffix(".json"),
        summary
        | {
            "rows_sha256": digest(target),
            "signature": signature(exe)[1],
            "scope": "Retrospective on 384 final losses of 4-ply training games only. First 128 informed this audit. The other 256 use the identical rule. All first bins are tried. Stop after a 2-drop witness and all saved replies, or exhaust every reply under each living root. Recheck witnesses on a second scripted simulator. Does not estimate policy lift.",
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("teacher", type=Path)
    ap.add_argument("--folder", type=Path, default=DATA)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", type=int, choices=(0, N, 2 * N))
    action.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    if args.publish:
        publish(args.folder, args.teacher)
    else:
        _, data = run(args.folder, args.teacher, args.start)
        print(summarize(data, args.start))
