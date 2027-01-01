"""One assigned decision, no replacement after a loss and no extra wait.

Results are hidden from the progress output. Run the separate release command
only after all of the prespecified natural games have terminated.
"""

import argparse
import time
from functools import lru_cache
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC, FOLDER
from perception.data.schemas import digest, write_json
from planning.long_horizon.protocol import panel, read_protocol
from planning.parallel import bounded, workers
from planning.state import seed_for

from .bridge_followup import advance, finish
from .compare_next import matches, verify_choice
from .futures import HOLD, LEGACY, actor_move, legacy, new_world
from .next_bench import read
from .next_controls import alternatives
from .next_search import BEAM, CHILDREN, WIDTH, search_next

PLAN = FOLDER / "next_ties.json"
ARMS = ("unchanged", "live", "tie", "next", "commit")
TURNS = (40, 80, 120, 160)
N = 2048
ROOT = "next-ties-v1"
CUTOFFS = (1, 2, 5, 20)


def design(folder):
    cfg = read(PLAN)
    if (
        cfg["id"] != ROOT
        or cfg["scheduler_enabled"]
        or tuple(cfg["arms"]) != ARMS
        or tuple(cfg["turns"]) != TURNS
        or cfg["games"] != N
        or cfg["profile"]
        != dict(
            hold=HOLD,
            width=WIDTH,
            beam=BEAM,
            children=CHILDREN,
            spatial=False,
            bins=512,
        )
        or cfg["reference_rows_sha256"]
        != digest(
            Path(__file__).resolve().parents[3] / "docs/research/v01/next-controls.csv"
        )
        or digest(folder / "inputs/legacy.pt") != LEGACY
    ):
        raise ValueError("different configuration or reference")
    seeds = [seed_for(cfg["seed_domain"], i) for i in range(N)]
    other = {r["episode_seed"] for r in read(folder / "snapshots.json")}
    p = read_protocol()
    for name, count in (
        ("stage", 4),
        ("test", 1),
        ("val", 1),
        ("confirmation", 2),
        ("sensor", 1),
    ):
        for j in range(count):
            other.update(panel(p, name, replicate=j))
    old = read(FOLDER / "vx03_followup.json")
    for key, n in (
        ("spatial-motion-probe-v1", 128),
        ("spatial-search-game-v1", 8),
        (old["seed_domain"], old["games"]),
    ):
        other.update(seed_for(key, i) for i in range(n))
    if other.intersection(seeds) or len(set(seeds)) != N:
        raise ValueError("assigned seeds overlap")
    code = {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in (
            "tie_trials",
            "next_controls",
            "next_search",
            "bridge_followup",
            "futures",
            "compare_next",
        )
    }
    sig = digest_obj([cfg, code, digest(CLASSIC), LEGACY])
    return [
        (folder, sig, i, s, TURNS[i % len(TURNS)], seed_for(cfg["plan_domain"], i))
        for i, s in enumerate(seeds)
    ]


def decisions(stats, unchanged):
    _, live, full = alternatives(stats)
    tie = bool(
        live["live_replies"]
        and full["live_replies"]
        and live["first_raw"] == full["first_raw"]
        and full["action"] != live["action"]
    )
    choice = full if tie else live
    return dict(
        unchanged=[unchanged],
        live=[live["action"]],
        tie=[choice["action"]],
        next=[full["action"]],
        commit=[choice["action"]] + ([choice["second"]] if tie else []),
    )


def result(world, history, prefix, gains, ended):
    # No administrative truncations are mixed into this fixed panel.
    if not ended or not world.is_finished():
        raise ValueError("episode did not end naturally")
    return dict(
        **finish(history),
        actions=history["actions"],
        tokens=history["tokens"],
        raw=[sum(gains[:k]) for k in CUTOFFS],
        alive20=int(len(gains) > 20),
        final=world.state_hash(),
        prior=prefix,
    )


def complete(env, p, ob, policy, prior, forced):
    rec = {
        **prior,
        "tokens": prior["tokens"].copy(),
        "actions": prior["actions"].copy(),
    }
    gains = []
    for j in range(p.max_turns - len(prior["tokens"])):
        a = forced[j] if j < len(forced) else actor_move(policy, ob)
        before = rec["score"]
        ob, end, _ = advance(env, ob, p, a, rec)
        gains.append(rec["score"] - before)
        if end:
            return result(env, rec, prior["score"], gains, True)
    raise ValueError("unexpected limit")


@lru_cache(maxsize=1)
def context(folder):
    world, p = new_world()
    branch, _ = new_world()
    if p.actions != 512 or p.hz != 50 or p.config_hash != digest(CLASSIC):
        raise ValueError("different environment")
    return world, branch, p, legacy(folder / "inputs/legacy.pt")


def sample(folder, sig, i, seed, turn, plan):
    world, branch, p, policy = context(folder)
    ob, _ = world.reset(seed)
    h = dict(tokens=[], actions=[], score=0, ticks=0, watermelon=0, clear=0)
    data = dict(signature=sig, index=i, seed=seed, turn=turn)
    for _ in range(turn - 1):
        ob, end, _ = advance(world, ob, p, actor_move(policy, ob), h)
        if end:
            return dict(
                **data,
                root=None,
                arms={"unchanged": result(world, h, h["score"], [], True)},
            )
    state = world.state_hash()
    next_move, stats = search_next(world, p, plan, enabled=False)
    preview = int(ob["global"][p.S : 2 * p.S].argmax())
    verify_choice(stats, next_move, preview)
    plans = decisions(stats, actor_move(policy, ob))
    snap = world.snapshot("exact")
    computed = {}
    outputs = {}
    for name, moves in plans.items():
        key = tuple(moves)
        if key not in computed:
            branch.restore(snap)
            if branch.state_hash() != state:
                raise ValueError("snapshot mismatch")
            computed[key] = complete(branch, p, ob, policy, h, moves)
        outputs[name] = computed[key]
    if world.state_hash() != state:
        raise ValueError("root changed")
    return dict(
        **data, root=state, preview=preview, stats=stats, plans=plans, arms=outputs
    )


def verify(q, sig, i, seed, turn):
    if (q["signature"], q["index"], q["seed"], q["turn"]) != (sig, i, seed, turn):
        raise ValueError("wrong assignment")
    runs = q["arms"]
    reached = q["root"] is not None
    if set(runs) != (set(ARMS) if reached else {"unchanged"}):
        raise ValueError("wrong conditions")
    for r in runs.values():
        n = r["drops"]
        if (
            not 0 < n == len(r["actions"]) == len(r["tokens"])
            or not r["final"]
            or not all(a in range(512) for a in r["actions"])
            or (n >= turn) != reached
            or r["alive20"] != int(n >= turn + 20)
            or len(r["raw"]) != len(CUTOFFS)
            or not 0 <= r["prior"] <= r["score"]
            or r["raw"] != sorted(r["raw"])
            or any(
                not 0 <= v <= r["score"] - r["prior"]
                or n < turn + k
                and v != r["score"] - r["prior"]
                for v, k in zip(r["raw"], CUTOFFS, strict=True)
            )
        ):
            raise ValueError("invalid terminal outcome")
    if not reached:
        return False
    original = runs["unchanged"]
    plans = q["plans"]
    stats = q["stats"]
    verify_choice(stats, plans["next"][0], q["preview"])
    if plans != decisions(stats, original["actions"][turn - 1]):
        raise ValueError("decision rule changed")
    matches([r["tokens"] for r in runs.values()])
    prefix = original["actions"][: turn - 1]
    firsts = {b["action"]: b for b in stats["branches"]}
    equal = {}
    for name, r in runs.items():
        z = plans[name]
        if (
            r["actions"][: turn - 1 + len(z)] != prefix + z
            or r["prior"] != original["prior"]
            or equal.setdefault(tuple(r["actions"][: turn + 1]), r) != r
        ):
            raise ValueError("different history or changed continuation")
        if r["drops"] > turn and r["tokens"][turn] != q["preview"]:
            raise ValueError("actual public NEXT differs")
        if name == "unchanged":
            continue
        b = firsts[z[0]]
        if (
            r["raw"][0] != b["first_raw"]
            or (r["drops"] == turn) != b["terminal"]
            or len(z) == 2
            and (r["raw"][1] != b["cumulative_raw"] or r["drops"] <= turn + 1)
        ):
            raise ValueError("realized drop differs from preview")
    return True


def read_case(task, write=False):
    folder, sig, i, seed, turn, _ = task
    dst = folder / ROOT / f"{i:04}.json"
    if not dst.exists():
        if not write:
            raise ValueError("incomplete assigned panel")
        row = sample(*task)
        verify(row, sig, i, seed, turn)
        write_json(dst, dict(record=row, sha=digest_obj(row)))
    item = read(dst)
    q = item["record"]
    if item["sha"] != digest_obj(q):
        raise ValueError("record changed")
    verify(q, sig, i, seed, turn)
    return q


def run(task):
    return read_case(task, True)["index"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=N)
    args = ap.parse_args()
    if not 0 <= args.start < args.stop <= N:
        raise ValueError("out of range")
    tasks = design(args.folder)[args.start : args.stop]
    (args.folder / ROOT).mkdir(exist_ok=True)
    t = time.monotonic()
    with workers(args.workers, force=True) as pool:
        for n, i in enumerate(bounded(pool, run, tasks, args.workers), 1):
            if n == 1 or n % 16 == 0 or n == len(tasks):
                print(n, len(tasks), i, round(time.monotonic() - t), flush=True)


if __name__ == "__main__":
    main()
