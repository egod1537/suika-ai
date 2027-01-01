"""Post hoc factorial breakdown of VX03. Reuse the registered opportunity only.

First placement is toward, outside, or PPO. At the next drop use a public
center or the PPO action on that branch. Every subsequent drop follows PPO.
The three existing trajectories are replayed and checked against their hashes.
"""

import argparse
import csv
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.public_records import export, subset, table
from planning.long_horizon.statistics import paired

from . import bridge_followup as vx
from .compare_next import matches
from .next_bench import read

FIRST = ("toward", "outside", "ppo")
SECOND = ("center", "ppo")
CELLS = tuple(f"{a}_{b}" for a in FIRST for b in SECOND)
ORIGINAL = {
    "toward_center": "toward",
    "outside_center": "outside",
    "ppo_ppo": "unchanged",
}
COLUMNS = (*vx.FIELDS, "first_points", "later_points")
COMPARISONS = (
    ("toward_center", "outside_center"),
    ("toward_ppo", "outside_ppo"),
    ("ppo_ppo", "outside_ppo"),
    ("ppo_ppo", "toward_ppo"),
    *((a + "_center", a + "_ppo") for a in FIRST),
)


def sources(folder, out, profile, actor):
    cfg, seeds = vx.design()
    doc = read(out / "vx03-followup.json")
    design = doc["design"]
    path = out / "vx03-followup.csv"
    if (
        doc["rows_sha256"] != digest(path)
        or design["plan"] != digest_obj(cfg)
        or design["profile"] != profile
        or actor != design["actor"]
        or actor != vx.LEGACY
        or design["seed_hash"] != digest_obj(seeds)
        or any(
            digest(Path(__file__).with_name(name + ".py")) != h
            for name, h in design["code"].items()
        )
    ):
        raise ValueError("source study changed")
    rows = {}
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            i = int(r["episode"])
            if seeds[i] != int(r["seed"]) or r["trace_sha256"] != rows.setdefault(
                i, r["trace_sha256"]
            ):
                raise ValueError("source episode changed")
    if set(rows) != set(range(len(seeds))):
        raise ValueError("incomplete cohort")
    selected = []
    for i, seed in enumerate(seeds):
        row = read(folder / "vx03-replication" / f"{i:04d}.json")
        q = row["game"]
        if (
            digest_obj(q) != rows[i]
            or row["hash"] != rows[i]
            or row["contract"] != digest_obj(design)
        ):
            raise ValueError("mismatched private episode")
        if vx.verify(q, seed):
            selected.append((i, q))
    if len(selected) != doc["eligible"] or len(selected) != 189:
        raise ValueError("changed eligibility")
    return doc, selected


def branch(env, obs, p, actor, centers, choice, first, second, prefix, initial, saved):
    before_turn = len(prefix["actions"])
    run = {
        **prefix,
        "tokens": prefix["tokens"].copy(),
        "actions": prefix["actions"].copy(),
    }
    strict = survived = 0
    for i in range(p.max_turns - before_turn):
        if i == 0:
            a = vx.public_action(
                "unchanged" if first == "ppo" else first,
                0,
                obs,
                p,
                env,
                actor,
                choice,
                centers,
            )
        elif i == 1:
            # Both non-PPO directions use the same public rule at turn two.
            a = vx.public_action(
                "unchanged" if second == "ppo" else "outside",
                1,
                obs,
                p,
                env,
                actor,
                choice,
                centers,
            )
            before = env.frame_state()["objects"]
        elif saved is not None:
            a = saved["actions"][before_turn + i]
        else:
            a = vx.actor_move(actor, obs)
        obs, end, events = vx.advance(env, obs, p, a, run)
        if i == 0:
            first_points = run["score"] - prefix["score"]
        if i < 2:
            points = run["score"] - prefix["score"]
        if i == 1:
            partners, _ = vx.trace(before, env.frame_state()["objects"], 1, events)
            targets = [vx.label(initial, choice[k]) for k in ("berry", "grape")]
            survived = int(not end)
            strict = int(survived and partners[:2] == targets)
        if end:
            break
    else:
        raise ValueError("drop cap")
    actions = run["actions"][before_turn:]
    item = dict(
        **vx.finish(run),
        placement=actions[0],
        reply=actions[1] if len(actions) > 1 else None,
        strict=strict,
        points=points,
        survived=survived,
        final=env.state_hash(),
        tokens=run["tokens"],
        actions=run["actions"],
    )
    if saved is not None and digest_obj(item) != digest_obj(saved):
        raise ValueError("changed recorded branch")
    return dict(
        **item,
        first_points=first_points,
        later_points=run["score"] - prefix["score"] - points,
    )


def sample(world, other, p, actor, centers, i, source):
    seed = source["seed"]
    turn = source["opportunity"]["turn"]
    obs, _ = world.reset(seed)
    prefix = dict(tokens=[], actions=[], score=0, ticks=0, watermelon=0, clear=0)
    for a in source["arms"]["unchanged"]["actions"][: turn - 1]:
        obs, dead, _ = vx.advance(world, obs, p, a, prefix)
        if dead:
            raise ValueError("dead prefix")
    preview = int(obs["global"][p.S : 2 * p.S].argmax())
    choice = vx.choose(*vx.public_inputs(world, obs, p), preview, p.radii)
    if not choice or preview != 1 or world.state_hash() != source["root"]:
        raise ValueError("different public opportunity")
    snapshot = world.snapshot("exact")
    objects = world.frame_state()["objects"]
    outcomes = {}
    for name in CELLS:
        other.restore(snapshot)
        if other.state_hash() != source["root"]:
            raise ValueError("drifting branch")
        current, following = name.split("_")
        saved = source["arms"].get(ORIGINAL.get(name))
        outcomes[name] = branch(
            other,
            obs,
            p,
            actor,
            centers,
            choice,
            current,
            following,
            prefix,
            objects,
            saved,
        )
    matches([q["tokens"] for q in outcomes.values()])
    return dict(
        episode=i,
        seed=seed,
        turn=turn,
        root=source["root"],
        initial=prefix["score"],
        **subset(choice, ("direction", "mid", "offset")),
        outcomes=outcomes,
    )


def flatten(x):
    rows = []
    for name, value in x["outcomes"].items():
        rows.append(
            dict(
                **subset(
                    x,
                    (
                        "episode",
                        "seed",
                        "turn",
                        "root",
                        "initial",
                        "direction",
                        "mid",
                        "offset",
                    ),
                ),
                cell=name,
                **subset(value, (*COLUMNS, "placement", "reply", "ticks", "final")),
            )
        )
    return rows


def check(rows):
    if len(rows) != len(CELLS) or {q["cell"] for q in rows} != set(CELLS):
        raise ValueError("incomplete factorial comparison")
    by = {q["cell"]: q for q in rows}
    keys = ("episode", "seed", "turn", "root", "initial", "direction", "mid", "offset")
    if len({tuple(q[k] for k in keys) for q in rows}) != 1:
        raise ValueError("unpaired state")
    for q in rows:
        if not (
            q["score"] == q["initial"] + q["points"] + q["later_points"]
            and 0 <= q["first_points"] <= q["points"]
            and q["later_points"] >= 0
            and 0 <= q["strict"] <= q["survived"] <= 1
            and q["survived"] == int(q["drops"] > q["turn"] + 1)
            and (q["reply"] is not None) == (q["drops"] > q["turn"])
        ):
            raise ValueError("inconsistent event counts")
    for a in FIRST:
        left, right = by[a + "_center"], by[a + "_ppo"]
        if any(left[k] != right[k] for k in ("placement", "first_points")):
            raise ValueError("changed first action")
        if a != "ppo":
            placement = (
                left["mid"]
                + (1 if a == "toward" else -1) * left["direction"] * left["offset"]
            )
            if left["placement"] != placement:
                raise ValueError("incorrect first placement")
    for a in rows:
        for b in rows:
            if (a["placement"], a["reply"]) == (b["placement"], b["reply"]) and any(
                a[k] != b[k] for k in (*COLUMNS, "ticks", "final")
            ):
                raise ValueError("same choices gave different continuation")
    return by


def statistics(groups):
    if not groups or len({q["ppo_ppo"]["seed"] for q in groups}) != len(groups):
        raise ValueError("duplicate seed or empty study")

    def values(cell, metric):
        return [g[cell][metric] for g in groups]

    totals = {name: {k: sum(values(name, k)) for k in COLUMNS} for name in CELLS}
    effects = {}
    for a, b in COMPARISONS:
        key = b + "-" + a
        effects[key] = {
            k: subset(
                paired(values(a, k), values(b, k)),
                ("delta", "ci", "wins", "ties", "n_games"),
            )
            for k in COLUMNS
        }
    agreement = {}
    for a in FIRST:
        other = values(a + "_center", "reply")
        actor = values(a + "_ppo", "reply")
        agreement[a] = dict(
            same=sum(
                x == y and x is not None for x, y in zip(other, actor, strict=True)
            ),
            live=sum(x is not None for x in other),
        )
    return dict(n=len(groups), total=totals, contrasts=effects, same_reply=agreement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    world, p = vx.new_world()
    other, _ = vx.new_world()
    model = args.folder / "inputs/legacy.pt"
    original, selected = sources(args.folder, args.out, p.config_hash, digest(model))
    actor = vx.legacy(model)
    centers = vx.offsets(vx.CLASSIC)
    folder = args.folder / "vx03-components"
    folder.mkdir(exist_ok=True)
    code = digest(Path(__file__))
    records = []
    for n, (i, q) in enumerate(selected, 1):
        path = folder / f"{i:04d}.json"
        key = digest_obj([q, code])
        if not path.exists():
            data = sample(world, other, p, actor, centers, i, q)
            write_json(path, dict(key=key, record=data, sha=digest_obj(data)))
        rec = read(path)
        if rec["key"] != key or rec["sha"] != digest_obj(rec["record"]):
            raise ValueError("different saved branch")
        records.append(check(flatten(rec["record"])))
        if n == 1 or n % 10 == 0 or n == len(selected):
            print(n, len(selected), i, flush=True)
    report = statistics(records)
    for arm, source in ORIGINAL.items():
        if subset(report["total"][arm], vx.FIELDS) != original["total"][source]:
            raise ValueError("changed original totals")
    rows = [q[c] for q in records for c in CELLS]
    path = args.out / "vx03-components.csv"
    export(path, table(tuple(rows[0]), rows))
    export(
        path.with_suffix(".json"),
        dict(
            **report,
            rows_sha256=digest(path),
            code_sha256=code,
            source_sha256=original["rows_sha256"],
            scope="Post hoc paired decomposition on the same selected 189 boards. Descriptive intervals only.",
        ),
    )
    for name, total in report["total"].items():
        print(name, total["strict"], total["points"], total["score"])


if __name__ == "__main__":
    main()
