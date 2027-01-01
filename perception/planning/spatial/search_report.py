"""Join original search, safety-filtered search and public NEXT with exact replays.

MCTS uses a smaller paired seed subset. It has 64 simulations, not necessarily
64 physics calls. Reused safety-filter prefixes count toward logical cost only.
"""

import argparse
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, subset, table

from .compare_next import games
from .compare_search import evaluate, read
from .stages import TARGETS, summarize

KEYS = (
    "episode",
    "seed",
    "score",
    "drops",
    "ticks",
    "terminal",
    "censored",
    "top",
    "clears",
    "sha256",
)


def episode_record(arm, summary, row):
    credit = row["ancestry"]["all"]
    if (
        row["arm"] != arm
        or any(row[k] != summary[k] for k in ("seed", "score", "drops"))
        or row["gameover"] != summary["terminal"]
        or bool(row["births"]) != summary["top"]
        or len(row["clears"]) != summary["clears"]
        or credit["turns"] != row["drops"]
        or credit["points"] != row["score"]
        or not 0 <= row["live_mass"] <= row["first_cycle_mass"] <= row["total_mass"]
        or row["live_through"] != row["drops"] - int(row["gameover"])
        or any(
            not row["eligible"].get(k, row["drops"] + 1) <= t <= row["live_through"]
            for k, t in row["held"].items()
        )
        or not 0 <= credit["own_points"] <= credit["points"]
        or not 0
        <= credit["live_multi"]
        <= credit["multi"]
        <= credit["merged"]
        <= row["drops"]
        or not row["held"].keys()
        <= row["eligible"].keys()
        <= row["ready"].keys()
        <= TARGETS.keys()
    ):
        raise ValueError("unmatched replay and original game")
    result = dict(
        arm=arm,
        **subset(summary, KEYS),
        live_mass=row["live_mass"],
        total_mass=row["total_mass"],
        first_birth=next(iter(row["births"]), None),
        first_clear=next(iter(row["clears"]), None),
        own_gain=credit["own_points"],
        other_gain=credit["points"] - credit["own_points"],
        merged=credit["merged"],
        multi=credit["multi"],
        live_multi=credit["live_multi"],
    )
    for name in TARGETS:
        for key in ("eligible", "held"):
            result[name + "_" + key] = row[key].get(name)
    return result


def join(original, follow, replay, logged):
    n = original["games"]
    if n != follow["episodes"] or original["mcts_games"] * 2 != n:
        raise ValueError("changed comparison panel")
    if (
        follow["contract"] != replay["source"]["contract"]
        or original["settings"]["profile"] != replay["source"]["profile"]
    ):
        raise ValueError("different replay protocol")
    arms = dict(original["arms"])
    for a, result in follow["arms"].items():
        if a in arms and result["episodes"] != arms[a]["episodes"]:
            raise ValueError("two versions of the reference")
        arms[a] = result
    if set(replay["by_arm"]) != set(arms):
        raise ValueError("different replay arms")
    expected = {(a, r["seed"]): r for a, data in arms.items() for r in data["episodes"]}
    full = {a: n // 2 if a in ("m0", "m1") else n for a in arms}
    order = [(e["episode"], e["seed"]) for e in arms["g0"]["episodes"]]
    if any(
        [(e["episode"], e["seed"]) for e in v["episodes"]] != order[: full[a]]
        for a, v in arms.items()
    ):
        raise ValueError("different order or MCTS subset")
    by_key = {(r["arm"], r["seed"]): r for r in logged}
    if (
        len(logged) != len(by_key)
        or by_key.keys() != expected.keys()
        or len(expected) != sum(full.values())
    ):
        raise ValueError("missing or duplicate games")
    rows = []
    for a in arms:
        group = [q for q in logged if q["arm"] == a]
        if len(group) != full[a] or digest_obj(summarize(group)) != digest_obj(
            replay["by_arm"][a]
        ):
            raise ValueError("changed replay statistics")
        for row in group:
            rows.append(episode_record(a, expected[a, row["seed"]], row))
    contrasts = {}
    for source in (original, follow):
        for d in source["differences"].values():
            key = d["treatment"] + "-" + d["baseline"]
            if key in contrasts:
                raise ValueError("duplicate contrast")
            contrasts[key] = d
    return dict(
        protocol=original["settings"],
        search=original["signature"],
        next=follow["contract"],
        games=n,
        mcts_games=n // 2,
        draws=original["draws"],
        arms=arms,
        held=replay["by_arm"],
        comparisons=contrasts,
        scope="Exploratory. Random starts with common public token prefixes. Elapsed times under shared load. Count reused prefix calls for logical budgets. MCTS pairs only on the first half.",
    ), rows


def publish(folder, out):
    original = evaluate(folder, 8, 4)
    follow = games(folder, 8)
    replay = read(folder / "stage-search.json")
    logged = read(folder / "stage-search-rows.json")
    summary, rows = join(original, follow, replay, logged)
    dest = out / "search-games.csv"
    export(dest, table(tuple(rows[0]), rows))
    export(dest.with_suffix(".json"), dict(**summary, rows_sha256=digest(dest)))
    print("replayed", len(rows), "games", len(summary["comparisons"]), "contrasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    parser.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = parser.parse_args()
    publish(args.folder, args.out)
