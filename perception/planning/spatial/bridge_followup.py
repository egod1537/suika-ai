"""Prospective two-decision VX03 check on a separate, predeclared development seed set.

No change to the frozen policy. No lookahead, extra wait or substituted token.
The simulator's entity identifiers are only used for labels after both actions.
"""

import argparse
import math
from collections import Counter
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.long_horizon.protocol import panel, read_protocol
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired
from planning.state import seed_for

from .aim_bench import label
from .bridge import PLAN, SIDES, choose, replies
from .drop_ancestry import trace
from .futures import CLASSIC, HOLD, LEGACY, actor_move, legacy, new_world, step
from .interval_proposals import public_inputs
from .next_bench import read
from .supports import offsets

PROPOSAL = PLAN.with_name("vx03_followup.json")
ARMS = (*SIDES, "unchanged")
FIELDS = ("strict", "points", "survived", "score", "drops", "watermelon", "clear")
PAIRS = (("toward", "outside"), ("unchanged", "outside"), ("unchanged", "toward"))


def design():
    cfg = read(PROPOSAL)
    if (
        cfg["scheduler_enabled"]
        or cfg["games"] != 1024
        or cfg["start"] != 40
        or tuple(cfg["arms"]) != ARMS
        or cfg["profile"] != dict(bins=512, hold=16, current=0, preview=1)
        or HOLD != 16
    ):
        raise ValueError("changed intervention")
    seeds = [seed_for(cfg["seed_domain"], i) for i in range(cfg["games"])]
    p = read_protocol()
    excluded = {seed_for("spatial-motion-probe-v1", i) for i in range(128)}
    for k, n in (
        ("stage", 4),
        ("val", 1),
        ("test", 1),
        ("confirmation", 2),
        ("sensor", 1),
    ):
        for j in range(n):
            excluded.update(panel(p, k, replicate=j))
    if excluded.intersection(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("overlapping seeds")
    return cfg, seeds


def public_action(arm, turn, ob, p, env, actor, choice, centers):
    if arm == "unchanged" or turn >= 2:
        return actor_move(actor, ob)
    if turn == 0:
        return (
            choice["mid"]
            + (1 if arm == "toward" else -1) * choice["direction"] * choice["offset"]
        )
    inputs = public_inputs(env, ob, p)
    if inputs[2] != 1:
        raise ValueError("not strawberry NEXT")
    return replies(*inputs, choice["berry"][:2], p.radii, centers)[1]


def advance(env, ob, p, a, history):
    if not ob["action_mask"][a]:
        raise ValueError("illegal drop")
    history["tokens"].append(int(ob["global"][: p.S].argmax()))
    after, reward, end, cut, meta = step(env, a)
    history["actions"].append(a)
    history["score"] += reward
    if (
        cut
        or env.score != history["score"]
        or meta["turn"] != len(history["actions"])
        or meta["total_physics_ticks"] != history["ticks"] + meta["physics_ticks"]
    ):
        raise ValueError("trajectory, termination or ticks differ")
    history["ticks"] = meta["total_physics_ticks"]
    for m in meta["merge_events"]:
        history["watermelon"] |= int(m["result_type"] == p.K - 1)
        history["clear"] |= int(is_double(m, p))
    return after, end, meta["merge_events"]


def finish(history):
    return dict(
        score=history["score"],
        drops=len(history["actions"]),
        ticks=history["ticks"],
        watermelon=history["watermelon"],
        clear=history["clear"],
    )


def from_root(env, ob, p, actor, arm, choice, centers, prior, objects):
    run = {
        **prior,
        "tokens": prior["tokens"].copy(),
        "actions": prior["actions"].copy(),
    }
    start = len(run["actions"])
    strict = 0
    points = 0
    survived = 0
    for i in range(p.max_turns - start):
        a = public_action(arm, i, ob, p, env, actor, choice, centers)
        if i == 1:
            before = env.frame_state()["objects"]
        ob, dead, events = advance(env, ob, p, a, run)
        if i <= 1:
            points = run["score"] - prior["score"]
        if i == 1:
            survived = int(not dead)
            contacts, _ = trace(before, env.frame_state()["objects"], 1, events)
            targets = [label(objects, choice[k]) for k in ("berry", "grape")]
            strict = int(survived and contacts[:2] == targets)
        if dead:
            break
    else:
        raise ValueError("unexpected drop limit")
    actions = run["actions"][start:]
    return dict(
        **finish(run),
        placement=actions[0],
        reply=actions[1] if len(actions) > 1 else None,
        strict=strict,
        points=points,
        survived=survived,
        final=env.state_hash(),
        tokens=run["tokens"],
        actions=run["actions"],
    )


def sample(world, branch, p, actor, centers, seed):
    ob, _ = world.reset(seed)
    history = dict(tokens=[], actions=[], score=0, ticks=0, watermelon=0, clear=0)
    opportunity = None
    for turn in range(1, p.max_turns + 1):
        k = int(ob["global"][: p.S].argmax())
        if turn >= 40 and k == 0 and opportunity is None:
            nxt = int(ob["global"][p.S : 2 * p.S].argmax())
            choice = choose(*public_inputs(world, ob, p), nxt, p.radii)
            if choice:
                opportunity = dict(turn=turn, preview=nxt)
                if nxt == 1:
                    root = world.state_hash()
                    snap = world.snapshot("exact")
                    objects = world.frame_state()["objects"]
                    arms = {}
                    for arm in ARMS:
                        branch.restore(snap)
                        if branch.state_hash() != root:
                            raise ValueError("snapshot changed")
                        arms[arm] = from_root(
                            branch, ob, p, actor, arm, choice, centers, history, objects
                        )
                    if world.state_hash() != root:
                        raise ValueError("changed selection state")
                    return dict(
                        seed=seed, opportunity=opportunity, root=root, arms=arms
                    )
        a = actor_move(actor, ob)
        ob, dead, _ = advance(world, ob, p, a, history)
        if dead:
            result = dict(
                **finish(history),
                tokens=history["tokens"],
                actions=history["actions"],
                final=world.state_hash(),
            )
            return dict(
                seed=seed,
                opportunity=opportunity,
                root=None,
                arms={"unchanged": result},
            )
    raise ValueError("unexpected initial drop limit")


def verify(q, seed):
    mark = q["opportunity"]
    eligible = mark is not None and mark["preview"] == 1
    arms = q["arms"]
    if (
        q["seed"] != seed
        or set(arms) != (set(ARMS) if eligible else {"unchanged"})
        or bool(q["root"]) != eligible
        or mark
        and (mark["turn"] < 40 or mark["preview"] not in range(3))
    ):
        raise ValueError("changed seed or eligibility")
    longest = max((x["tokens"] for x in arms.values()), key=len)
    for a in arms.values():
        n = a["drops"]
        if (
            n != len(a["actions"])
            or len(a["tokens"]) != n
            or a["tokens"] != longest[:n]
            or not 0 < n <= a["ticks"]
            or a["score"] < 0
            or any(v not in range(512) for v in a["actions"])
        ):
            raise ValueError("changed stream or action")
        if mark and a["tokens"][mark["turn"] - 1] != 0:
            raise ValueError("not cherry")
        if eligible:
            i = mark["turn"] - 1
            if (
                a["actions"][:i] != arms["unchanged"]["actions"][:i]
                or a["placement"] != a["actions"][i]
                or a["reply"] != (a["actions"][i + 1] if n > i + 1 else None)
                or n > i + 1
                and a["tokens"][i + 1] != 1
                or not 0 <= a["strict"] <= a["survived"] <= 1
                or a["survived"] != int(n > i + 2)
                or not 0 <= a["points"] <= a["score"]
            ):
                raise ValueError("inconsistent intervention")
    return eligible


def exact(wins, losses):
    n = wins + losses
    return min(
        1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / (2**n)
    )


def stats(data):
    selected = [q for q in data if q["root"]]
    if not selected:
        raise ValueError("no eligible roots")

    def effect(rows, a, b, k):
        def col(name):
            return [r["arms"].get(name, r["arms"]["unchanged"])[k] for r in rows]

        v = paired(col(a), col(b))
        return {j: v[j] for j in ("delta", "ci", "wins", "ties", "n_games")} | dict(
            losses=len(rows) - v["wins"] - v["ties"]
        )

    comparisons = {}
    for a, b in PAIRS:
        contrasts = {k: effect(selected, a, b, k) for k in FIELDS}
        contrasts["all_score"] = effect(data, a, b, "score")
        comparisons[b + "-" + a] = contrasts
    primary = comparisons["outside-toward"]["strict"]
    totals = {
        s: {k: sum(q["arms"][s][k] for q in selected) for k in FIELDS} for s in ARMS
    }
    return dict(
        n=len(data),
        eligible=len(selected),
        total=totals,
        comparisons=comparisons,
        first_opportunity=dict(
            Counter(
                str(q["opportunity"]["preview"]) if q["opportunity"] else "none"
                for q in data
            )
        ),
        exact_two_sided=exact(primary["wins"], primary["losses"]),
    )


def publish(folder, out, signature, seeds):
    rows = []
    public = []
    for i, seed in enumerate(seeds):
        record = read(folder / f"{i:04d}.json")
        observation = record["game"]
        if record["contract"] != digest_obj(signature) or record["hash"] != digest_obj(
            observation
        ):
            raise ValueError("changed measurement")
        verify(observation, seed)
        rows.append(observation)
        marker = observation["opportunity"] or {}
        for s, q in observation["arms"].items():
            public.append(
                dict(
                    episode=i,
                    seed=seed,
                    turn=marker.get("turn"),
                    preview=marker.get("preview"),
                    root=observation["root"],
                    arm=s,
                    **{
                        k: q.get(k)
                        for k in (*FIELDS, "placement", "reply", "ticks", "final")
                    },
                    trace_sha256=record["hash"],
                )
            )
    result = stats(rows)
    target = out / "vx03-followup.csv"
    export(target, table(tuple(public[0]), public))
    export(
        out / "vx03-followup.json",
        dict(design=signature, rows_sha256=digest(target), **result),
    )
    print(
        result["first_opportunity"],
        result["comparisons"]["outside-toward"],
        result["exact_two_sided"],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = cli.parse_args()
    cfg, seeds = design()
    world, p = new_world()
    branch, _ = new_world()
    centers = offsets(CLASSIC)
    model = args.folder / "inputs/legacy.pt"
    if digest(model) != LEGACY or p.actions != 512 or p.hz != 50:
        raise ValueError("different actor or physics")
    actor = legacy(model)
    folder = args.folder / "vx03-replication"
    folder.mkdir(exist_ok=True)
    signature = dict(
        profile=p.config_hash,
        actor=LEGACY,
        plan=digest_obj(cfg),
        seed_hash=digest_obj(seeds),
        code={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "bridge_followup",
                "bridge",
                "futures",
                "drop_ancestry",
                "interval_proposals",
            )
        },
    )
    contract = digest_obj(signature)
    for i, seed in enumerate(seeds):
        target = folder / f"{i:04d}.json"
        if not target.is_file():
            q = sample(world, branch, p, actor, centers, seed)
            verify(q, seed)
            write_json(target, dict(game=q, hash=digest_obj(q), contract=contract))
        if i == 0 or (i + 1) % 32 == 0:
            print(i + 1, len(seeds), flush=True)
    publish(folder, args.out, signature, seeds)


if __name__ == "__main__":
    main()
