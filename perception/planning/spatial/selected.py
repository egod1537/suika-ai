"""Training-only counterfactuals on a deliberately selected 64-bin Classic trajectory.

This data never enters the fixed, fresh, sensor or locked panels. The fixed
suffix is an outcome label. Input contains only the visible pre-decision board,
the two known fruit and the candidate moves. The unseen sequence is kept out.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import psutil

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import REPO
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.state import Profile, public_board

FIXTURE = Path(__file__).resolve().parents[2] / "configs/strategy/selected_case.json"
PROFILE = REPO / "configs/steam-classic.json"
START = 369


def case():
    from merge_sim import Simulator

    src = json.loads(FIXTURE.read_bytes())
    if (
        src["usage"] != "selected-training-only"
        or src["profile"] != PROFILE.name
        or src["turns"] != len(src["actions"])
        or src["delay"] != 28
        or src["actions"][START : START + 3] != [20, 13, 63]
    ):
        raise ValueError("different selected evidence")
    env = Simulator(str(PROFILE))
    p = Profile.of(env, PROFILE, classic=True)
    if p.actions != 64 or p.hz != 50:
        raise ValueError("wrong study profile")
    env.reset(src["seed"])
    return env, p, src


def speed(ob, p):
    rows = ob["objects"][ob["object_mask"]]
    return float(np.linalg.norm(rows[:, 2:4] * p.velocity, axis=1).max(initial=0.0))


def desktop(env, p, action, delay, *, sample=False):
    if (
        not env.can_drop()
        or env.is_finished()
        or delay < 0
        or not 0 <= action < p.actions
    ):
        raise ValueError("illegal timing or drop")
    score = env.score
    env.begin_desktop_decision_at_position(action, env.action_position(action))
    while not env.is_finished() and not env.can_drop():
        env.tick()
    motion = {}
    n = 0
    while not env.is_finished():
        if sample and n in (0, 16, 28, 40, 55):
            motion[str(n)] = speed(env.observe(), p)
        if n == delay:
            break
        env.tick()
        n += 1
    info = env.last_result()[-1]
    merges = info["merge_events"]
    if info["error"] or sum(m["points"] for m in merges) != env.score - score:
        raise ValueError("incomplete event accounting")
    return dict(
        action=action,
        delay=delay,
        waited=n,
        score=env.score,
        gain=env.score - score,
        terminal=env.is_terminated(),
        truncated=env.is_truncated(),
        tick=info["total_physics_ticks"],
        speed=motion,
        events=merges,
        clear=sum(is_double(m, p) for m in merges),
        birth=sum(m["result_type"] == p.K - 1 for m in merges),
    )


def root():
    env, p, src = case()
    for a in src["actions"][:START]:
        desktop(env, p, a, src["delay"])
    frame = env.frame_state()
    if (env.score, frame["current_token"], frame["next_token"]) != (3754, 2, 3):
        raise ValueError("selected prefix mismatch")
    return env, p, src


def replay(env, p, src):
    all_rows = []
    for a in src["actions"][START:]:
        all_rows.append(desktop(env, p, a, src["delay"]))

    def occurrence(k):
        return [i + START + 1 for i, q in enumerate(all_rows) if q[k]]

    if (
        not env.is_finished()
        or env.score != src["score"]
        or occurrence("clear") != src["clear"]
        or occurrence("birth") != [k for k in src["birth"] if k > START]
        or env.frame_state()["termination_reason"] != src["end"]
    ):
        raise ValueError("selected suffix mismatch")
    return dict(
        turns=START + len(all_rows),
        score=env.score,
        birth=occurrence("birth"),
        clear=occurrence("clear"),
        milestones={
            str(i): all_rows[i - START - 1]
            for i in (370, 371, 372, 374, 382, 384, 518, 608)
        },
    )


def outcome(env, p, src, a, delay):
    turns = []
    for i in range(START, START + 3):
        if env.is_finished():
            break
        turns.append(
            desktop(
                env,
                p,
                a if i == START else src["actions"][i],
                delay if i == START else src["delay"],
                sample=i == START,
            )
        )
    clear = next((START + i + 1 for i, r in enumerate(turns) if r["clear"]), None)
    record = dict(
        action=a,
        x=env.action_position(a),
        delay=delay,
        steps=turns,
        clear=clear,
        terminal=env.is_terminated(),
        censored=env.is_truncated(),
        score=env.score,
        through=START + len(turns),
    )
    if clear:
        for i in range(START + 3, 384):
            if env.is_finished():
                break
            desktop(env, p, src["actions"][i], src["delay"])
            record["through"] = i + 1
        record["survival_after"] = {
            str(n): bool(
                record["through"] > clear + n
                or (record["through"] == clear + n and not env.is_finished())
            )
            for n in (2, 10)
        }
        record["score_at_last"] = env.score
    return record


def contrast(board, rows):
    # Training pairs are conditional on this one historical continuation only.
    out = []
    for positive in rows:
        if not positive["clear"]:
            continue
        for negative in rows:
            if not negative["terminal"] or negative["clear"] or negative["censored"]:
                continue
            ax = positive["action"] == negative["action"]
            timing = positive["delay"] == negative["delay"]
            if ax == timing:
                continue
            first = positive["steps"][0]["gain"] - negative["steps"][0]["gain"]
            local = (
                abs(positive["action"] - negative["action"]) == 1
                if timing
                else abs(positive["delay"] - negative["delay"]) == 1
            )
            if not local and first >= 0:
                continue
            axis = "position" if timing else "timing"
            options = sorted((r["action"], r["delay"]) for r in (positive, negative))
            out.append(
                dict(
                    inputs=dict(board=board, options=options),
                    labels=dict(
                        positive=options.index((positive["action"], positive["delay"])),
                        first_delta=first,
                        horizon_delta=positive["score"] - negative["score"],
                        metric="clear vs gameover by third drop",
                        local=local,
                        axis=axis,
                    ),
                )
            )
    return out


def run(folder):
    env, p, src = root()
    snapshot = env.snapshot("exact")
    board = public_board(env.observe(), p)
    fingerprint = digest_obj(board)
    summary = replay(env, p, src)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (a, d) in enumerate(
        [(k, 28) for k in range(64)] + [(20, k) for k in range(66) if k != 28]
    ):
        env.restore(snapshot)
        if digest_obj(public_board(env.observe(), p)) != fingerprint:
            raise ValueError("counterfactual root changed")
        rows.append(outcome(env, p, src, a, d))
        if (i + 1) % 20 == 0:
            print(i + 1, "of 129", flush=True)
    by_x = sorted(r["action"] for r in rows if r["delay"] == 28 and r["clear"])
    by_t = sorted(r["delay"] for r in rows if r["action"] == 20 and r["clear"])
    pairs = contrast(board, rows)
    result = dict(
        usage=src["usage"],
        source=src["source"],
        profile=digest(PROFILE),
        fixture=digest(FIXTURE),
        conditions=dict(
            prefix=START,
            turn=START + 1,
            delay_origin="first can_drop",
            fixed_suffix=[13, 63],
            bins=64,
        ),
        board_hash=fingerprint,
        summary=summary,
        rows=rows,
        positions=by_x,
        delays=by_t,
        pairs=len(pairs),
    )
    write_json(folder / "selected-sweep.json", result)
    write_json(
        folder / "training-pairs.json",
        dict(usage=src["usage"], source=digest_obj(result), pairs=pairs),
    )
    print("positions", by_x, "delays", by_t, "contrasts", len(pairs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/ai-study"))
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    run(ap.parse_args().folder)
