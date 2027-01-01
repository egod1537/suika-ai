"""One preselected inward wall sample, separate from the frozen 16 + 4 x 12 search.

The discovery games (all their starting seeds) and the test split are excluded.
The best surviving reply is an opportunity bound. It is not the planner's choice.
"""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import cluster_mean
from planning.state import seed_for

from .futures import HOLD, new_world, restore, step
from .interval_bench import plan, verify
from .interval_proposals import public_inputs, surface
from .next_bench import read
from .reply_proposals import variants

DISCOVERY = (101, 141, 244, 356, 377, 430, 525, 738, 992)
OFFSET = 3
ANCHORS = (0, 102, 204, 307, 409, 511)
WIDTH = 12
MIN_KIND = 5


def partition(bank, discovery=DISCOVERY):
    forbidden = set()
    for i in discovery:
        if bank[i]["index"] != i or bank[i]["split"] not in ("train", "val"):
            raise ValueError("unknown discovery source")
        forbidden.add(bank[i]["episode_seed"])
    return [
        r
        for r in bank
        if r["split"] in ("train", "val") and r["episode_seed"] not in forbidden
    ], forbidden


def option(xs, current, objects, radii, original):
    """All coordinates in world units. Predicted hits are proposals, never success labels."""
    if (
        len(xs) != 512
        or not np.all(np.diff(xs) > 0)
        or len(set(original)) != WIDTH
        or len(original) != WIDTH
        or tuple(original[:6]) != ANCHORS
        or not all(0 <= a < 512 for a in original)
    ):
        raise ValueError("original NEXT list required")
    ids, _ = surface(xs, current, radii, objects)
    eligible = []
    for end, inner, direction in ((0, OFFSET, -1), (511, 511 - OFFSET, 1)):
        i = ids[end]
        if i < 0 or ids[inner] != i:
            continue
        x, y, k = objects[i]
        radius = radii[k]
        if k < MIN_KIND or direction * (xs[inner] - x) <= 0:
            continue
        for xx, yy, kind in objects:
            if k != kind or direction * (x - xx) <= 0 or abs(yy - y) > radius:
                continue
            gap = math.hypot(xx - x, yy - y) - 2 * radius
            if gap <= radius:
                eligible.append((gap / radius, abs(yy - y) / radius, end, inner, k))
    if not eligible:
        return None
    gap, dy, end, inner, kind = min(eligible)
    result = dict(
        end=end,
        proposed=inner,
        kind=kind,
        gap_r=gap,
        dy_r=dy,
        removed=None,
        reason="present",
    )
    if inner in original:
        return result
    # Retain the anchor set, all unique first-hit intervals and the highest match center.
    matches = sorted((-y, x) for x, y, k in objects if k == current)
    center = int(np.abs(xs - matches[0][1]).argmin()) if matches else None
    bins = np.cumsum(np.r_[0, ids[1:] != ids[:-1]])
    redundant = []
    for j, a in enumerate(original[6:], 6):
        same = [abs(a - b) for b in original if b != a and bins[b] == bins[a]]
        if same and a != center:
            redundant.append((min(same), -j, a))
    if not redundant:
        return result | dict(reason="protected")
    return result | dict(removed=min(redundant)[-1], reason="swap")


def chance_record(env, node, prev, b):
    env.restore(node)
    _, raw, dead, cut, info = step(env, b)
    if cut or info["error"]:
        raise ValueError("bad timing trial")
    # Diagnostic labels only. Both partners of a counted event existed before NEXT.
    old = [
        m for m in info["merge_events"] if m["first"] in prev and m["second"] in prev
    ]
    return dict(
        action=b,
        raw=int(raw),
        terminal=bool(dead),
        ticks=info["physics_ticks"],
        old_count=len(old),
        old_points=sum(m["points"] for m in old),
        old_kinds=[m["input_type"] for m in old],
    )


def best(replies):
    if len(replies) != WIDTH or len({q["action"] for q in replies}) != WIDTH:
        raise ValueError("changed reply count")
    survived = [q["raw"] for q in replies if not q["terminal"]]
    return dict(live=len(survived), score=max(survived, default=None))


def intervene(env, child, p, record):
    legal, xs, k, objects = public_inputs(env, child, p)
    original = variants(legal, xs, k, objects, p.radii)["orig"]
    replies = record["replies"]
    if set(original) != {q["action"] for q in replies}:
        raise ValueError("different reference proposals")
    target = option(xs, k, objects, p.radii, original)
    out = dict(
        first=record["action"],
        gain=record["first_raw"],
        target=target,
        base=best(replies),
    )
    if not target or target["removed"] is None:
        return out | dict(wall=out["base"])
    node = env.snapshot("exact")
    prev = {v["id"] for v in env.frame_state()["objects"]}
    old, new = [
        chance_record(env, node, prev, target[key]) for key in ("removed", "proposed")
    ]
    ref = next(o for o in replies if o["action"] == old["action"])
    if old["raw"] != ref["raw"] or old["terminal"] != ref["terminal"]:
        raise ValueError("changed discarded action")
    wall = best([q if q != ref else new for q in replies])
    return out | dict(wall=wall, old=old, new=new)


def evaluate(board, probes):
    if board["split"] not in ("val", "train") or HOLD != 16:
        raise ValueError("development fixed-16 only")
    world, p, _ = restore(board)
    saved = world.snapshot("exact")
    env, _ = new_world()
    rows = []
    for q in probes:
        if not q["replies"]:
            continue
        env.restore(saved)
        env.reseed_future(
            seed_for("spatial-chance", seed_for("spatial-branch", board["index"]))
        )
        child, g, dead, cut, _ = step(env, q["action"])
        if (
            dead
            or cut
            or g != q["first_raw"]
            or int(child["global"][: p.S].argmax()) != board["next"]
        ):
            raise ValueError("different public queue")
        child["global"][p.S : 2 * p.S] = 0
        rows.append(intervene(env, child, p, q))
    if len(probes) != 16 or len(rows) > 4 or world.state_hash() != board["state_hash"]:
        raise ValueError("changed search budget or state")
    return dict(index=board["index"], episode=board["episode_seed"], children=rows)


def compare(values):
    pairs = [
        (group, b - a) for group, a, b in values if a is not None and b is not None
    ]
    return dict(
        n=len(values),
        both=len(pairs),
        found=sum(a is None and b is not None for _, a, b in values),
        lost=sum(a is not None and b is None for _, a, b in values),
        neither=sum(a is None and b is None for _, a, b in values),
        wins=sum(v > 0 for _, v in pairs),
        ties=sum(v == 0 for _, v in pairs),
        losses=sum(v < 0 for _, v in pairs),
        difference=cluster_mean([g for g, v in pairs], [v for g, v in pairs]),
    )


def summary(rows):
    children = [(r["episode"], q) for r in rows for q in r["children"]]
    changed = [(e, q) for e, q in children if "new" in q]

    def outcome(r, name):
        return max(
            (q["gain"] + q[name]["score"] for q in r["children"] if q[name]["live"]),
            default=None,
        )

    def scores(group):
        return compare([(e, q["base"]["score"], q["wall"]["score"]) for e, q in group])

    def report(key):
        batch = [q[key] for _, q in changed]
        return dict(
            n=len(batch),
            live=sum(not r["terminal"] for r in batch),
            with_old_pair=sum(r["old_count"] > 0 for r in batch),
            old_points=sum(r["old_points"] for r in batch),
            all_points=sum(r["raw"] for r in batch),
            ticks=sum(r["ticks"] for r in batch),
        )

    delta = {}
    for name in ("old_count", "raw", "terminal", "old_points"):
        get = (
            (lambda r: int(r["old_count"] > 0))
            if name == "old_count"
            else (lambda r: int(r[name]))
        )
        delta[name if name != "old_count" else "with_old_pair"] = cluster_mean(
            [e for e, q in changed], [get(q["new"]) - get(q["old"]) for _, q in changed]
        )
    return dict(
        roots=len(rows),
        episodes=len({r["episode"] for r in rows}),
        considered=len(children),
        changed=len(changed),
        reasons=dict(
            Counter(
                q["target"]["reason"] if q["target"] else "no_pair" for _, q in children
            )
        ),
        base_calls=16 * len(rows) + 12 * len(children),
        audit_extra_calls=2 * len(changed),
        discarded=report("old"),
        replacement=report("new"),
        spot_delta=delta,
        replies=scores(children),
        swaps=scores(changed),
        two_drop=compare(
            [(r["episode"], outcome(r, "base"), outcome(r, "wall")) for r in rows]
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=1000)
    args = ap.parse_args()
    folder = args.folder
    sig, signature = plan(folder)
    bank = read(folder / "snapshots.json")
    available, excluded = partition(bank)
    todo = [r for r in available if r["index"] < args.count]
    if len(bank) != 1000 or not todo or not 1 <= args.count <= len(bank):
        raise ValueError("invalid sample")
    cache = folder / "wall-bank"
    cache.mkdir(exist_ok=True)
    source = {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in ("wall_audit", "reply_proposals", "interval_proposals")
    }
    results = []
    for r in todo:
        src = folder / "interval-bank" / f"{r['index']:04}.json"
        stamp = digest_obj([source, signature, digest(src), r["state_hash"]])
        path = cache / src.name
        if not path.exists():
            rec = read(src)
            verify(folder, r, rec, sig, signature)
            item = dict(source=stamp, **evaluate(r, rec["stats"]["next1"]["probes"]))
            write_json(path, dict(**item, sha=digest_obj(item)))
        q = read(path)
        if (
            q.pop("sha") != digest_obj(q)
            or q["source"] != stamp
            or q["episode"] in excluded
        ):
            raise ValueError("stale proposal probe")
        results.append(q)
        if len(results) % 50 == 0:
            print(len(results), len(todo), flush=True)
    result = dict(
        source=source,
        discovery=DISCOVERY,
        excluded=len(excluded),
        specification=dict(offset=OFFSET, minimum_kind=MIN_KIND, anchors=ANCHORS),
        summary=summary(results),
        rows=results,
    )
    write_json(folder / f"wall-{args.count}.json", result)
    print(result["summary"])


if __name__ == "__main__":
    main()
