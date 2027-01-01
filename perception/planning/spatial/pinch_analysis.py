"""Selected training diagnostics on a fixed suffix in a 64-bin Classic game.

Attempt every first move and every second response *only* in the specified
discrete timing pair. Neither the suffix nor fruit identities enter a policy.
"""

import argparse
import base64
from collections import Counter
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.state import public_board

from .motion import act
from .selected import PROFILE, case
from .stage_replay import csv_rows
from .supports import disks, layout, mass

SEED = 1054
ARM = "3:w1/11/28"
ROOT = 345
LAGS = (8, 16, 24, 32)


def move(env, action, delay):
    _, _, terminal, cut, info = act(env, drop_bin=action, hold_ticks=delay)
    if cut or terminal != env.is_finished() or not terminal and not env.can_drop():
        raise ValueError("incomplete Classic branch")
    return info


def exhaustive(env, p, first, second, prior):
    if env.is_finished() or p.actions != 64:
        raise ValueError("need a live 64-bin root")
    initial = env.score
    first_alive = []
    responses = []
    gains = Counter()
    root = env.state_hash()
    for a in range(p.actions):
        child = env.clone()
        move(child, a, first)
        if child.is_finished():
            continue
        first_alive.append(a)
        middle = child.score
        choices = []
        for b in range(p.actions):
            end = child.clone()
            move(end, b, second)
            if a == prior:
                gains[str(end.score - middle)] += 1
            if not end.is_finished():
                choices.append([b, end.score - initial])
        responses.append(dict(first=a, live=choices))
    if env.state_hash() != root:
        raise ValueError("root was modified")
    n = sum(len(r["live"]) for r in responses)
    return dict(
        first_ticks=first,
        second_ticks=second,
        first_alive=first_alive,
        trials=len(first_alive) * p.actions,
        live=n,
        after_original=dict(gains),
        branches=responses,
        diagnosis="one_drop_dead_end"
        if not first_alive
        else "two_drop_dead_end"
        if not n
        else "live_pair",
    )


def earlier(env, p, actions):
    """Explore one change before the fixed suffix. A failed branch proves no global bound."""
    turn = env.frame_state()["turn"]
    board = public_board(env.observe(), p)
    groups = []
    prefix = env.state_hash()
    for a in range(p.actions):
        copy = env.clone()
        seq = []
        for i in range(turn, len(actions)):
            info = move(copy, a if i == turn else actions[i], 28)
            seq.append(copy.score)
            if copy.is_finished():
                break
        live = not copy.is_finished()
        groups.append(
            dict(
                action=a,
                first_score=seq[0],
                score=seq[-1],
                last=info["turn"],
                live=live,
                after=info["turn"] - turn - int(not live),
            )
        )
    if env.state_hash() != prefix:
        raise ValueError("early source changed")
    ref = groups[actions[turn]]
    if ref["live"] or ref["last"] != 347 or ref["score"] != 3594:
        raise ValueError("original suffix mismatch")
    return dict(
        turn=turn,
        lag=ROOT - turn,
        board=board,
        actual=actions[turn],
        groups=groups,
        survivors=[q["action"] for q in groups if q["live"]],
        before_347=sum(q["last"] < 347 for q in groups),
        survival={
            str(h): sum(q["after"] >= h for q in groups)
            for h in LAGS
            if h <= len(actions) - turn
        },
    )


def markers(env, p, seed, actions, turns):
    env.reset(seed)
    since = None
    trace = []
    for i, a in enumerate(actions, 1):
        move(env, a, 28)
        if i not in turns:
            continue
        balls = list(disks(env.frame_state()["objects"], p, PROFILE))
        view, below = layout(balls, p.width)
        if since is None:
            since = below
        now = {(o["id"], o["k"]) for o in balls}
        trace.append(
            dict(
                turn=i,
                score=env.score,
                mass=mass(now),
                same_ids=len(since & now),
                same_mass=mass(since & now),
                still_below=len(since & below),
                **view,
            )
        )
        if i == turns[-1]:
            break
    if [q["turn"] for q in trace] != list(turns):
        raise ValueError("missing diagnostic board")
    return trace


def run(folder, source):
    env, p, example = case()
    s = csv_rows(source)[ARM, SEED]
    actions = list(base64.b64decode(s["actions_b64"], validate=True))
    if len(actions) != 347 or actions[345] != 13 or int(s["score"]) != 3594:
        raise ValueError("unrecognized selected case")
    top = markers(env, p, SEED, actions, (324, 338, 345, 346, 347))
    clear = markers(env, p, example["seed"], example["actions"], (338, 369, 372))
    env.reset(SEED)
    early = []
    for i, a in enumerate(actions[:ROOT], 1):
        move(env, a, 28)
        if ROOT - i in LAGS:
            q = earlier(env, p, actions)
            early.append(q)
            print("before", i, len(q["survivors"]), q["before_347"], flush=True)
    public = public_board(env.observe(), p)
    late = []
    for u, v in [(28, 28), (28, 16), (16, 16), (16, 28)]:
        q = exhaustive(env, p, u, v, actions[ROOT])
        late.append(q)
        print(
            u,
            v,
            len(q["first_alive"]),
            q["live"],
            q["trials"],
            q["after_original"],
            flush=True,
        )
    if (
        late[0]["first_alive"] != [*range(8, 18), 51, 52, 53]
        or late[0]["live"]
        or late[0]["trials"] != 832
        or late[0]["after_original"] != {"15": 32, "0": 32}
        or top[0]["under_n"] != 13
        or top[-1]["same_mass"] != 86
        or top[-1]["same_ids"] != 13
        or any(q["under_n"] for q in clear[:2])
    ):
        raise ValueError("reference evidence changed")
    out = folder / "ai-study"
    out.mkdir(exist_ok=True, parents=True)
    write_json(
        out / "pinch.json",
        dict(
            spec=dict(
                usage="selected-training-only",
                profile=p.config_hash,
                source=digest(source),
                seed=SEED,
                arm=ARM,
                turn=ROOT,
                root_public=digest_obj(public),
                fixed_suffix_end=len(actions),
            ),
            positive=clear,
            negative=top,
            public=public,
            early=early,
            late=late,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = ap.parse_args()
    run(args.folder, args.csv)
