"""Re-read archived actions on their original simulator. Never sample a new action."""

import argparse
import base64
from collections import defaultdict
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.long_horizon.inventory_report import combine, flatten, integer, summary
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import cluster_mean

from .score_balance import GOAL, VALUE, inspect
from .selected import FIXTURE, PROFILE, case
from .stage_replay import csv_rows, read, replay


class Observe:
    """Forward the normal audited replay and retain event times and parents."""

    def __init__(self, env):
        self.native = env
        self.parents = {}
        self.events = []
        self.ticks = 0

    def __getattr__(self, key):
        return getattr(self.native, key)

    def step_classic_interval(self, **kw):
        result = self.native.step_classic_interval(**kw)
        meta = result[-1]
        turn = meta["turn"]
        for e in meta["merge_events"]:
            a, b = e["first"], e["second"]
            key = f"{e['tick']}-{min(a, b)}-{max(a, b)}"
            parents = [self.parents[x] for x in (a, b) if x in self.parents]
            child = e["result_id"]
            if child is not None:
                if child in self.parents:
                    raise ValueError("duplicate generated object")
                self.parents[child] = key
            self.events.append(
                {
                    "first": a,
                    "second": b,
                    "id": key,
                    "parents": parents,
                    "tick": e["tick"],
                    "drop": turn,
                    "points": e["points"],
                    "child": child,
                    "kind": 10 if child is None else e["result_type"],
                    "clear": child is None,
                }
            )
        self.ticks = meta["total_physics_ticks"]
        return result


FIELDS = (
    "ticks",
    "merges",
    "number_removed",
    "first_high_stage_drop",
    "live_through",
    "live_mass",
    "total_mass",
    "W_eligible",
    "W_held",
)


def unpack(record):
    game = {
        k: integer(record[k]) for k in (*FIELDS, "episode", "score", "seed", "drops")
    }
    game.update(
        arm=record["arm"],
        watermelon=game["first_high_stage_drop"] is not None,
        termination_reason="gameover",
    )
    if (
        game["live_through"] != game["drops"] - 1
        or not 0 <= game["live_mass"] < game["total_mass"]
        or not game["ticks"]
    ):
        raise ValueError("incomplete natural episode")
    return combine(game, record)


def measure(env, profile, game, arm, episode, hold):
    watch = Observe(env)
    observed = replay(watch, profile, game, hold=hold, save=False)
    row = observed["row"]
    incoming, book, gap = inspect(
        observed | {"merges": watch.events}, row["live_through"]
    )
    if (
        not row["gameover"]
        or book.points != row["score"]
        or book.eligible != row["eligible"]
        or book.held != row["held"]
        or book.births != row["births"]
        or book.clears != row["clears"]
    ):
        raise ValueError("native and archival events disagree")
    q = flatten(row | {"episode": episode, "arm": arm}, incoming, book, gap)
    q.update(
        ticks=watch.ticks,
        merges=len(book.seen),
        number_removed=len(book.clears),
        first_high_stage_drop=next(iter(book.births), None),
        live_through=book.live_through,
        live_mass=book.live_mass,
        total_mass=book.total,
        W_eligible=book.eligible.get("W"),
        W_held=book.held.get("W"),
    )
    unpack(q)
    return q


def aggregate(rows):
    by_arm = defaultdict(list)
    games = []
    seen = set()
    for row in rows:
        q = unpack(row)
        pair = q["arm"], q["seed"]
        if pair in seen:
            raise ValueError("duplicate action trace")
        seen.add(pair)
        games.append(q)
        by_arm[q["arm"]].append(q)
    births = [g for g in games if g["birth"] is not None]
    both = [g for g in games if g["pair"] is not None]
    return {
        "summary": summary(games),
        "arms": {k: summary(items) for k, items in by_arm.items()},
        "conditional": {
            "same_drop_given_first": cluster_mean(
                [g["seed"] for g in births], [g["parent_drop_lag"] == 0 for g in births]
            ),
            "next_tick_given_first": cluster_mean(
                [g["seed"] for g in births], [g["parent_tick_lag"] == 1 for g in births]
            ),
            "no_birth_given_pair": cluster_mean(
                [g["seed"] for g in both], [g["birth"] is None for g in both]
            ),
        },
    }


def save(out, label, rows, sources):
    path = out / (label + ".csv")
    result = aggregate(rows)
    export(path, table(tuple(rows[0]), rows))
    result.update(
        sources=sources,
        units_per_point=GOAL,
        credit_units=list(VALUE),
        rows_sha256=digest(path),
        scope="Retrospective per-game accounting only. Arms share natural seed prefixes. The selected positive example is kept separate. Do not pool across profiles or delays.",
    )
    export(path.with_suffix(".json"), result)
    print(label, {k: v for k, v in result["summary"].items() if "histogram" not in k})


def archive(scores, out):
    env, p, _ = case()
    src = read(out / "study.json")["stages_64"]["source"]
    milestones = scores.with_name("milestones.csv")
    if (
        src["csv"] != digest(scores)
        or src["profile"] != p.config_hash
        or src["milestones"] != digest(milestones)
    ):
        raise ValueError("different archived inputs")
    data = csv_rows(scores)
    target = csv_rows(milestones)
    arms = sorted({k for k, s in data})
    if len(arms) != 12 or data.keys() != target.keys() or len(data) != 1536:
        raise ValueError("incomplete action table")
    rows = []
    for i, seed in enumerate(range(1000, 1128)):
        for arm in arms:
            g = data[arm, seed]
            ref = target[arm, seed]
            game = {
                "seed": seed,
                "score": int(g["score"]),
                "drops": int(g["turns"]),
                "actions": list(base64.b64decode(g["actions_b64"], validate=True)),
                "end": g["end"],
                "terminal": True,
            }
            q = measure(env, p, game, arm, i, int(g["delay"]))
            if (
                g["end"] != "danger_line"
                or g["clear"]
                or q["number_removed"]
                or q["first_high_stage_drop"] != integer(g["birth"])
                or q["W_held"] != integer(ref["W"])
                or any(
                    q[k] != int(ref[k]) for k in ("live_mass", "total_mass", "score")
                )
            ):
                raise ValueError("different archived trajectory")
            rows.append(q)
        if (i + 1) % 4 == 0:
            print("verified", len(rows), "of 1536", flush=True)
    save(out, "stock-study", rows, src)


def selected(out):
    env, p, game = case()
    q = measure(env, p, game, "selected", 0, game["delay"])
    save(
        out,
        "stock-selected",
        [q],
        {"profile": digest(PROFILE), "example": digest(FIXTURE)},
    )


def search(folder, out):
    from .compare_next import ALL, setup, verify_game
    from .compare_search import check
    from .futures import new_world
    from .one_step_games import ARMS, obtain

    env, p = new_world()
    sig, old = setup(folder)
    sources = {"profile": digest(CLASSIC)}
    expected = {}
    for label in ("search-games", "one-step-games"):
        data = read(out / (label + ".json"))
        sources[label] = digest(out / (label + ".json"))
        if data["rows_sha256"] != digest(out / (label + ".csv")):
            raise ValueError("different published game table")
        for arm, stats in data["arms"].items():
            episodes = stats["episodes"]
            if expected.setdefault(arm, episodes) != episodes:
                raise ValueError("changed shared references")
    if set(expected) != {*ALL, *ARMS, "m0", "m1", "random", "ppo"}:
        raise ValueError("wrong search arms")
    rows = []
    for arm, entries in expected.items():
        for i, ref in enumerate(entries):
            if arm in ALL:
                g = verify_game(folder, arm, i, sig, old)
            elif arm in ARMS:
                g = obtain(folder, arm, i, sig, old)
            else:
                g = check(folder, arm, i, old["spec"], old["signature"])
            q = measure(env, p, g, arm, i, 16)
            if any(
                q[k] != ref[k] for k in ("episode", "seed", "score", "drops", "ticks")
            ):
                raise ValueError("different search history")
            rows.append(q)
        print(arm, len(rows), flush=True)
    if len(rows) != 88:
        raise ValueError("missing search run")
    sources["next"] = sig
    sources["definition"] = digest_obj(old["spec"])
    save(out, "stock-search", rows, sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", choices=("study", "selected", "search"))
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    if args.which == "study":
        if not args.scores:
            parser.error("need the original scores CSV")
        archive(args.scores, args.out)
    elif args.which == "selected":
        selected(args.out)
    else:
        search(args.folder, args.out)
