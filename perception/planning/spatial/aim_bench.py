"""One preselected VX01 state per archived fixed-16 episode, no policy updates."""

import argparse
from collections import Counter
from math import hypot
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export
from planning.state import seed_for

from .aim import PLAN, aim, handoff, summary
from .drop_ancestry import trace
from .futures import HOLD, new_world, step
from .interval_proposals import public_inputs
from .next_bench import read
from .paired_edges import compare


def label(before, target):
    x, y, k = target
    hits = [
        o["id"]
        for o in before
        if o["type"] == k and hypot(x - o["x"], y - o["y"]) < 1e-5
    ]
    if len(hits) != 1:
        raise ValueError("ambiguous target identity")
    return hits[0]


def probe(w, p, branch, q, seed, turn, k, preview):
    # All public proposals, including the replacement, are fixed before labeling.
    start = w.state_hash()
    snap = w.snapshot("exact")
    before = w.frame_state()["objects"]
    pair = [label(before, q["first"]), label(before, q["other"])]
    actions = sorted(
        set(q["control"] + q["alternative"] + list(q["positions"].values()))
    )
    outcomes = {}
    for a in actions:
        branch.restore(snap)
        branch.reseed_future(seed_for("vx01-unseen", seed, turn))
        _, score, done, cut, info = step(branch, a)
        if cut:
            raise ValueError("truncated first drop")
        contacts, points = trace(
            before, branch.frame_state()["objects"], k, info["merge_events"]
        )
        outcomes[a] = dict(
            action=a,
            first_target=int(contacts[:1] == pair[:1]),
            second_target=int(contacts[:2] == pair),
            chain=len(contacts),
            score=score,
            chain_score=points,
            dead=int(done),
        )
    if w.state_hash() != start:
        raise ValueError("modified archived board")
    return dict(
        turn=turn,
        k=k,
        preview=preview,
        board=start,
        **{name: v for name, v in q.items() if name not in ("first", "other")},
        signed_gap_over_width=q["gap"] / p.width,
        trials={name: outcomes[a] for name, a in q["positions"].items()},
        gains={
            str(a): u["score"] if not u["dead"] else None for a, u in outcomes.items()
        },
    )


def replay(w, p, branch, g):
    if g["mode"] != "fixed16" or g["termination_reason"] != "gameover" or HOLD != 16:
        raise ValueError("wrong timing or source")
    ob, _ = w.reset(g["seed"])
    item = None
    for t, r in enumerate(g["trace"], 1):
        if r["waits"] or r["token"] != int(ob["global"][: p.S].argmax()):
            raise ValueError("changed trajectory")
        if item is None and t >= 100:
            q = aim(*public_inputs(w, ob, p), p.radii)
            if q is not None:
                item = probe(
                    w,
                    p,
                    branch,
                    q,
                    g["seed"],
                    t,
                    r["token"],
                    int(ob["global"][p.S : 2 * p.S].argmax()),
                )
        ob, _, terminal, cut, info = step(w, r["action"])
        if (
            cut
            or terminal != (t == len(g["trace"]))
            or w.score != r["score"]
            or info["total_physics_ticks"] != r["ticks"]
            or info["turn"] != t
        ):
            raise ValueError("archive mismatch")
    if w.score != g["score"] or t != g["drops"]:
        raise ValueError("partial archive")
    return item


def coverage(rows):
    scores = {"control": [], "alternative": []}
    for q in rows:
        before, after = q["control"], q["alternative"]
        goals = q["positions"]
        if (
            len(set(before)) != 16
            or len(set(after)) != 16
            or before[:8] != after[:8]
            or set(after) - set(before)
            != ({goals["toward"]} if q["reason"] == "replaced" else set())
            or q["reason"] == "replaced"
            and goals["center"] not in set(before) & set(after)
        ):
            raise ValueError("invalid matched 16-slot comparison")
        for tag, values in scores.items():
            candidates = [q["gains"][str(a)] for a in q[tag]]
            values.append(max((v for v in candidates if v is not None), default=None))
    return dict(
        reasons=dict(Counter(q["reason"] for q in rows)),
        calls_per_method=16 * len(rows),
        physical_trials=sum(len(q["gains"]) for q in rows),
        best=compare(scores["control"], scores["alternative"]),
    )


def run(folder, archive, out):
    cfg = read(PLAN)
    if cfg["scheduler_enabled"] or cfg["profile"] != dict(
        bins=512, hold=16, width=16, reserve=4, protected_anchors=8
    ):
        raise ValueError("changed VX01 plan")
    contract = read(folder / "motion-probe-128.json")["contract"]
    w, p = new_world()
    branch, _ = new_world()
    records = []
    seen = set()
    omitted = []
    for i in range(128):
        batch = read(folder / "motion-v2" / f"{i:03}.json")
        g = batch["games"][0]
        if batch["contract"] != contract or g["seed"] in seen:
            raise ValueError("duplicate or changed game")
        seen.add(g["seed"])
        r = replay(w, p, branch, g)
        if r:
            records.append(dict(episode=i, **r))
        else:
            omitted.append(i)
        if (i + 1) % 16 == 0:
            print(i + 1, len(records), flush=True)
    hist = handoff(archive)
    result = dict(
        id="VX01",
        plan=digest_obj(cfg),
        label="one-step retrospective development comparisons",
        previous=dict(
            sha=digest(archive),
            coverage=summary(hist),
            panels={
                k: summary([r for r in hist if r["panel"] == k])
                for k in ("single", "lookahead")
            },
        ),
        current=dict(
            contract=contract,
            profile=p.config_hash,
            excluded=omitted,
            coverage=summary(records),
            budget=coverage(records),
        ),
    )
    export(out / "vx01.json", result)
    export(out / "vx01-rows.json", records)
    print(result["current"]["coverage"]["total"])
    print(result["current"]["budget"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    run(args.folder, args.archive, args.output)
