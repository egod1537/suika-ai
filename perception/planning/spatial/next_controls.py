"""Split candidate, reply-feasibility and two-step ranking effects on frozen roots.

The first item in the original beam is the best single-drop action with the
same pool and tie order. A second control keeps this order but requires a live
reply when any branch has one. All paths execute only the first action.
"""

import argparse
import time
from functools import lru_cache
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.parallel import bounded, workers

from .compare_next import aggregate_rollouts, matches, read_probe
from .futures import STREAMS, legacy, restore, rollout
from .next_bench import RUN, read, setup
from .next_search import BUDGET, WIDTH, select

CACHE = "next-controls"


def alternatives(stats):
    beam = stats["branches"]
    if (
        not beam
        or stats["first_candidates"] != WIDTH
        or len({r["action"] for r in beam}) != len(beam)
        or any(
            r["action"] not in range(512)
            or not 0 <= r["live_replies"] <= r["replies"]
            or bool(r["terminal"]) != (stats["first_live"] == 0)
            for r in beam
        )
        or any(a["first"] < b["first"] for a, b in zip(beam, beam[1:]))
        or stats["calls"] != WIDTH + sum(b["replies"] for b in beam)
        or stats["calls"] > BUDGET
    ):
        raise ValueError("invalid ordered shortlist")
    first = beam[0]
    viable = next((r for r in beam if r["live_replies"]), first)
    chosen = select(beam)
    return first, viable, chosen


def variants(ref, stats):
    actions = {}
    calls = {}
    observations = {}
    for k in "01":
        full = "next" + k
        original = "g" + k + "_safe"
        actions[original] = ref["actions"][original]
        calls[original] = BUDGET
        candidates = alternatives(stats[full])
        for tag, item in zip(("one" + k, "live" + k, full), candidates, strict=True):
            actions[tag] = item["action"]
            calls[tag] = WIDTH if tag.startswith("one") else stats[full]["calls"]
            observations[tag] = dict(
                first_score=item["first_raw"],
                survived=not item["terminal"],
                live_replies=item["live_replies"],
                replies=item["replies"],
            )
        if actions[full] != ref["actions"][full] or calls[full] != ref["calls"][full]:
            raise ValueError("original choice changed")
    return actions, calls, observations


@lru_cache(maxsize=1)
def actor(folder):
    return legacy(folder / "inputs/legacy.pt")


def simulate(folder, board, missing):
    if not missing:
        return {}
    world, p, ob = restore(board)
    snapshot = world.snapshot("exact")
    policy = actor(folder)
    groups = {}
    for action in sorted(missing):
        out = []
        for stream in range(STREAMS):
            world.restore(snapshot)
            out.append(rollout(board, "ppo", stream, world, p, ob, policy, action))
        groups[str(action)] = out
    return groups


def check(board, groups, actions, info, ref):
    if not {str(a) for a in actions.values()} <= groups.keys():
        raise ValueError("missing selected action")
    for i in range(STREAMS):
        matches(
            [[board["current"], board["next"]]]
            + [q[i]["tokens"] for q in groups.values()]
        )
    values = {k: aggregate_rollouts(groups[str(a)], a) for k, a in actions.items()}
    for name, metrics in values.items():
        if name in ref["values"] and metrics != ref["values"][name]:
            raise ValueError("outcome of reference action changed")
        if name not in info:
            continue
        y = info[name]
        for sample in groups[str(actions[name])]:
            first = sample["outcomes"][0]
            if (
                first["score"] != y["first_score"]
                or first["survived"] != y["survived"]
                or any(q["censored"] for q in sample["outcomes"])
            ):
                raise ValueError("different immediate outcome")
    return values


def run(task):
    folder, root, source, signature, write = task
    i = root["index"]
    ref = read_probe(folder, root, source)
    origin = folder / RUN / f"branch-{i:04d}.json"
    saved = read(origin)
    actions, calls, info = variants(ref, saved["stats"])
    groups = saved["results"]
    missing = {a for a in actions.values() if str(a) not in groups}
    path = folder / CACHE / f"{i:04d}.json"
    tag = digest_obj([signature, i, root["state_hash"], digest(origin), actions])
    if not path.exists():
        if not write:
            raise ValueError(f"new control missing at {i}")
        extra = simulate(folder, root, missing)
        check(root, groups | extra, actions, info, ref)
        write_json(path, dict(tag=tag, extra=extra, sha=digest_obj(extra)))
    data = read(path)
    if (
        data["tag"] != tag
        or data["sha"] != digest_obj(data["extra"])
        or set(data["extra"]) != set(map(str, missing))
    ):
        raise ValueError("different action or rollout")
    values = check(root, groups | data["extra"], actions, info, ref)
    return dict(
        index=i,
        episode=ref["episode"],
        phase=ref["phase"],
        actions=actions,
        calls=calls,
        values=values,
        choices=info,
        new=len(missing),
    )


def inputs(folder, count, write=False):
    sig, _ = setup(folder)
    bank = read(folder / "snapshots.json")
    if not 1 <= count <= len(bank) == 1000 or any(
        i != r["index"] for i, r in enumerate(bank)
    ):
        raise ValueError("wrong bank")
    tag = digest_obj(
        [
            sig,
            digest(Path(__file__)),
            digest(Path(__file__).with_name("compare_next.py")),
        ]
    )
    tasks = [(folder, r, sig, tag, write) for r in bank[:count] if r["split"] != "test"]
    if not tasks:
        raise ValueError("empty selection")
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = ap.parse_args()
    tasks = inputs(args.folder, args.count, True)
    (args.folder / CACHE).mkdir(exist_ok=True)
    t = time.monotonic()
    added = 0
    with workers(args.workers, force=True) as pool:
        for n, r in enumerate(bounded(pool, run, tasks, args.workers), 1):
            added += r["new"]
            if n == 1 or n % 25 == 0 or n == len(tasks):
                print(
                    n,
                    len(tasks),
                    r["index"],
                    added,
                    round(time.monotonic() - t),
                    flush=True,
                )


if __name__ == "__main__":
    main()
