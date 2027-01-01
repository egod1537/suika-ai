"""After one retrospective terminal intervention, return control to the frozen PPO.

This is a diagnosis conditioned on the last decision. At that point a simulator
knows which bins survive +16. No other oracle, later wait or next-action outcome
is used to choose the first move. Results are not policy-level improvements.
"""

import argparse
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.cycles import is_double
from planning.long_horizon.public_records import export, subset, table
from planning.long_horizon.statistics import paired

from . import terminal_grid
from .compare_next import matches
from .futures import HOLD, LEGACY, actor_move, legacy, new_world, step
from .margin_audit import select
from .next_bench import read

POOLS = ("plain16", "reserve16", "uniform16")
LAGS = (1, 2, 5, 20)
STRATEGIES = (
    "observed",
    *(name + suffix for name in POOLS for suffix in ("", "_1", "_8")),
    "grid512",
)
MEASURES = (
    *(f"alive_{k}" for k in LAGS),
    "score_first",
    "final_score",
    "extra_drops",
    "additional_top",
    "additional_clears",
)


def choose(grid):
    """Use only membership, reward and survival at +16. Ties go to lower bins."""
    if len(grid) != 512 or [q["trial_action"] for q in grid] != list(range(512)):
        raise ValueError("expected full grid")
    (original,) = [q["trial_action"] for q in grid if q["original"]]
    if grid[original]["live_16"]:
        raise ValueError("not a loss")
    options = {"observed": (original, 0)}
    for name in POOLS:
        for distance in (1, 8):
            a, b, n = select(grid, name, distance)
            options[name] = (a if a is not None else original, 16)
            options[f"{name}_{distance}"] = (b if b is not None else original, 16 + n)
    viable = [q for q in grid if q["live_16"]]
    best = (
        max(viable, key=lambda q: (q["points_16"], -q["trial_action"]))["trial_action"]
        if viable
        else original
    )
    options["grid512"] = (best, 512)
    return options


def play(world, p, actor, ob, game, trial):
    b = trial["trial_action"]
    actions = []
    tokens = []
    scores = []
    initial = world.score
    previous = game["trace"][-2]["ticks"] if game["drops"] > 1 else 0
    top = removed = 0
    for j in range(p.max_turns - game["drops"] + 1):
        k = b if not j else actor_move(actor, ob)
        if not ob["action_mask"][k]:
            raise ValueError("illegal continuation")
        tokens.append(int(ob["global"][: p.S].argmax()))
        actions.append(k)
        ob, gain, end, cut, meta = step(world, k)
        if (
            cut
            or meta["turn"] != game["drops"] + j
            or previous + meta["physics_ticks"] != meta["total_physics_ticks"]
            or gain + (scores[-1] if j else initial) != world.score
        ):
            raise ValueError("inconsistent replay")
        previous = meta["total_physics_ticks"]
        scores.append(world.score)
        if j == 0 and (
            gain != trial["points_16"]
            or previous != trial["ticks_16"]
            or int(not end) != trial["live_16"]
            or tokens[0] != trial["current"]
        ):
            raise ValueError("counterfactual does not match exhaustive grid")
        if j == 1 and tokens[1] != trial["preview"]:
            raise ValueError("changed public preview")
        for event in meta["merge_events"]:
            removed += int(is_double(event, p))
            top += int(event["result_type"] == p.K - 1)
        if end:
            break
    else:
        raise ValueError("unexpected decision limit")
    return dict(
        actions=actions,
        tokens=tokens,
        scores=scores,
        first=b,
        final_hash=world.state_hash(),
        ticks=previous,
        score_first=scores[0],
        final_score=world.score,
        extra_drops=len(actions) - 1,
        additional_top=top,
        additional_clears=removed,
        **{f"alive_{h}": int(len(actions) > h) for h in LAGS},
    )


def measure(game, grid, root, actor):
    world, p, obs = terminal_grid.prefix(game)
    chosen = actor_move(actor, obs)
    if world.state_hash() != root or chosen != game["trace"][-1]["action"]:
        raise ValueError("wrong starting state or policy")
    snap = world.snapshot("exact")
    branch, _ = new_world()
    records = {}
    for b, _ in choose(grid).values():
        if str(b) in records:
            continue
        branch.restore(snap)
        if branch.state_hash() != root:
            raise ValueError("divergent branch")
        records[str(b)] = play(branch, p, actor, obs, game, grid[b])
    return records


def rows(i, game, grid, records):
    seed = game["seed"]
    choices = choose(grid)
    actual = choices["observed"][0]
    if (
        set(records) != {str(b) for b, _ in choices.values()}
        or game["trace"][-1]["action"] != actual
    ):
        raise ValueError("unexpected branch set")
    matches([q["tokens"] for q in records.values()])
    for b, q in records.items():
        n = len(q["actions"])
        if (
            n != len(q["tokens"])
            or n != len(q["scores"])
            or n != q["extra_drops"] + 1
            or q["first"] != int(b)
            or q["first"] != q["actions"][0]
            or q["score_first"] != q["scores"][0]
            or q["final_score"] != q["scores"][-1]
            or any(q[f"alive_{h}"] != int(n > h) for h in LAGS)
            or any(x > y for x, y in zip(q["scores"], q["scores"][1:]))
            or q["alive_1"] != grid[int(b)]["live_16"]
        ):
            raise ValueError("inconsistent continuation")
    base = records[str(actual)]
    if (
        base["extra_drops"]
        or base["final_score"] != game["score"]
        or base["ticks"] != game["ticks"]
    ):
        raise ValueError("not the recorded final outcome")
    return [
        dict(
            index=i,
            seed=seed,
            turn=game["drops"],
            method=name,
            action=b,
            calls=cost,
            trace_sha256=digest_obj(records[str(b)]),
            **subset(records[str(b)], (*MEASURES, "ticks", "final_hash")),
        )
        for name, (b, cost) in choices.items()
    ]


def summary(data):
    groups = {k: [r for r in data if r["method"] == k] for k in STRATEGIES}
    seq = [q["seed"] for q in groups["observed"]]
    if (
        not seq
        or len(seq) != len(set(seq))
        or len(data) != len(seq) * len(groups)
        or any([q["seed"] for q in items] != seq for items in groups.values())
    ):
        raise ValueError("incomplete paired terminal study")

    def col(k, metric):
        return [r[metric] for r in groups[k]]

    def effect(a, b, metric):
        return subset(
            paired(col(a, metric), col(b, metric)),
            ("n_games", "delta", "ci", "wins", "ties"),
        )

    contrasts = {}
    pairs = (
        [("observed", k) for k in (*POOLS, "grid512")]
        + [(a, f"{a}_{d}") for a in POOLS for d in (1, 8)]
        + [("plain16", "uniform16"), ("plain16", "reserve16")]
    )
    for a, b in pairs:
        contrasts[b + "-" + a] = {
            k: effect(a, b, k)
            for k in (
                "alive_1",
                "alive_2",
                "alive_5",
                "alive_20",
                "score_first",
                "final_score",
                "extra_drops",
            )
        }
    return dict(
        n=len(seq),
        totals={
            name: {k: sum(col(name, k)) for k in (*MEASURES, "calls")}
            for name in groups
        },
        contrasts=contrasts,
    )


def publish(folder, out):
    archive = read(folder / "motion-probe-128.json")
    reference = read(folder / "terminal-512-128.json")
    weights = folder / "inputs/legacy.pt"
    p = terminal_grid.__file__
    tag = digest_obj(
        [
            archive["contract"],
            digest(Path(p)),
            digest(Path(p).with_name("interval_proposals.py")),
        ]
    )
    if (
        HOLD != 16
        or archive["spec"]["actor"] != LEGACY
        or digest(weights) != LEGACY
        or archive["n"] != 128
        or archive["contract"] != digest_obj(archive["spec"])
        or reference["contract"] != tag
        or len(reference["rows"]) != 128
    ):
        raise ValueError("wrong actor, archive or timing")
    actor = legacy(weights)
    data = []
    base = folder / "terminal-continuations"
    base.mkdir(exist_ok=True)
    code = digest_obj(
        [
            digest(Path(__file__)),
            digest(Path(__file__).with_name("margin_audit.py")),
            LEGACY,
        ]
    )
    for i, r in enumerate(reference["rows"]):
        path = folder / "terminal-512" / f"{i:03}.json"
        if not path.is_file() or r != terminal_grid.checked(
            (folder, i, archive["contract"], tag)
        ):
            raise ValueError("missing or inconsistent terminal source")
        game = read(folder / "motion-v2" / path.name)["games"][0]
        old = read(path)
        grid = old["rows"]
        dest = base / path.name
        signature = digest_obj([code, old["sha"], i])
        if not dest.exists():
            item = measure(game, grid, old["root"], actor)
            write_json(dest, dict(key=signature, items=item, sha=digest_obj(item)))
        item = read(dest)
        if item["key"] != signature or item["sha"] != digest_obj(item["items"]):
            raise ValueError("changed cached trajectory")
        data.extend(rows(i, game, grid, item["items"]))
        if (i + 1) % 16 == 0:
            print(i + 1, 128, flush=True)
    report = summary(data)
    for key in (*POOLS, "grid512"):
        if (
            report["totals"][key]["alive_1"]
            != reference["summary"]["waits"]["16"]["any" if key == "grid512" else key]
        ):
            raise ValueError("coverage changed")
    dest = out / "terminal-followup.csv"
    export(dest, table(tuple(data[0]), data))
    export(
        dest.with_suffix(".json"),
        dict(
            **report,
            rows_sha256=digest(dest),
            grid=tag,
            code=code,
            scope="Observed PPO losses only. One perfect +16 simulation filter at the last decision. Relative to the original score on the same natural seed. The 512-action arm maximizes immediate surviving points, not future score.",
        ),
    )
    for k in ("observed", *POOLS, "grid512"):
        print(k, report["totals"][k])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = cli.parse_args()
    publish(args.folder, args.out)
