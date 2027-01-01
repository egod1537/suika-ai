"""Account for raw scores and the live gap to a watermelon in sealed replays.

No intervention, new trajectories or training. Apply only after the panel is
fully released. Canonical input and residual credits reconcile exactly with the
score, including any removal. All diagnostics here are exploratory.
"""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.spatial.score_balance import (
    ANCESTRY,
    GOAL,
    KINDS,
    SCORES,
    SPAWN,
    VALUE,
    amount,
    check,
    inspect,
    needed,
)
from planning.spatial.stages import LIMITS

from .curves import read
from .evidence import JOB
from .panel_audit import CLEAN, reconstruct
from .panel_data import metadata
from .panels import comparisons, pooled
from .public_records import export, table
from .publish_panels import check_selection
from .statistics import paired_games

COLUMNS = {"in": SPAWN, "end": KINDS, "crossing": KINDS, "closest": KINDS}
KEYS = ("episode", "seed", "drops", "score")


def identity(game):
    return (("job", "train_seed") if "job" in game else ("arm",)) + KEYS


def flatten(game, incoming, book, gap):
    rec = {k: game[k] for k in identity(game)}
    rec["entered"] = amount(incoming) / GOAL
    rec["remaining"] = amount(book.counts) / GOAL
    for k in ("in", "end", "crossing", "closest"):
        counts = {"in": incoming, "end": book.counts}.get(k)
        if counts is None:
            counts = gap[k]
            rec[k + "_need"] = needed(counts) if counts is not None else None
        rec.update(
            {
                f"{k}_{i}": counts[i] if counts is not None else None
                for i in range(COLUMNS[k])
            }
        )
    rec.update(
        {k: gap[k] for k in ("closest_drop", "pair_drop", "pair_frames", *ANCESTRY)}
    )
    return rec


def verified_entries(path, rows, actor):
    """Read each sealed episode once, matching actor, initial state and replay index."""
    if not JOB.fullmatch(rows[0]["job"]) or path.name != rows[0]["job"]:
        raise ValueError("unexpected job identity")
    rec, m, tag = metadata(path)
    refs = path / "replay_index.json"
    if (
        m["actor_sha256"] != actor
        or m["train_seed"] != rows[0]["train_seed"]
        or tag != rows[0]["tag"]
        or digest(refs) != rec["artifacts"]["replay-index"]["sha256"]
    ):
        raise ValueError("changed replay index or policy")
    for row, ref in zip(rows, read(refs)["clean"], strict=True):
        file = f"replays/clean/{row['episode']:03d}.json.gz"
        if (
            ref["file"] != file
            or digest(path / file) != ref["sha256"]
            or rec["files"][file] != ref["sha256"]
            or any(
                row[k] != ref[k]
                for k in (
                    "episode",
                    "seed",
                    "score",
                    "drops",
                    "initial_hash",
                    "final_hash",
                )
            )
        ):
            raise ValueError("changed episode")
        with gzip.open(path / file, "rt", encoding="utf8") as src:
            entry = json.load(src)
        replay = entry["replay"]
        if (
            entry["identity"] != m["identity"]
            or entry["actor_sha256"] != actor
            or entry["mode"] != "clean"
            or replay["tokens"] != ref["tokens"]
            or replay["seed"] != row["seed"]
            or replay["final_hash"] != row["final_hash"]
        ):
            raise ValueError("different generated stream or policy")
        yield row, entry


def observations(path, rows, actor):
    for row, entry in verified_entries(path, rows, actor):
        incoming, book, gap = inspect(entry["replay"], row["live_through"])
        if (
            book.eligible.get("W") != integer(row["W_eligible"])
            or book.held.get("W") != integer(row["W_held"])
            or next(iter(book.births), None) != integer(row["first_high_stage_drop"])
            or book.live_mass != row["live_mass"]
            or len(book.clears) != row["number_removed"]
        ):
            raise ValueError("different milestone")
        yield flatten(row, incoming, book, gap)


def integer(x):
    return None if x in ("", None) else int(x)


def combine(game, record):
    if any(str(record[k]) != str(game[k]) for k in identity(game)):
        raise ValueError("different panel row")
    counts = {
        k: [integer(record[f"{k}_{i}"]) for i in range(n)] for k, n in COLUMNS.items()
    }
    incoming, final = counts["in"], counts["end"]
    merges = check(
        incoming,
        final,
        score=game["score"],
        clears=game["number_removed"],
        merges=int(game["merges"]),
        mass=game["total_mass"],
    )
    if (
        sum(incoming) != game["drops"]
        or bool(merges[-2]) != game["watermelon"]
        or amount(incoming) != float(record["entered"]) * GOAL
        or amount(final) != float(record["remaining"]) * GOAL
    ):
        raise ValueError("altered credit or outcome")
    first = integer(game["W_eligible"])
    last = game["live_through"]
    closest = integer(record["closest_drop"])
    birth, held = map(integer, (game["first_high_stage_drop"], game["W_held"]))
    pair = integer(record["pair_drop"])
    frames = int(record["pair_frames"])
    times = [integer(record[k]) for k in ANCESTRY]
    if birth is None:
        if any(t is not None for t in times):
            raise ValueError("unexpected watermelon ancestry")
    else:
        older, t1, newer, t2, t3 = times
        if (
            any(t is None for t in times)
            or not 0 < older <= newer <= birth <= game["drops"]
            or not 0 < t1 <= t2 <= t3 <= game["ticks"]
            or newer < birth
            and pair is None
            or older < newer
            and t1 == t2
            or newer < birth
            and t2 == t3
        ):
            raise ValueError("inconsistent watermelon timing")
    extra = {"entered": amount(incoming) / GOAL, "remaining": amount(final) / GOAL}
    for k in ("crossing", "closest"):
        stock = counts[k]
        gap = integer(record[k + "_need"])
        if first is None:
            if gap is not None or any(n is not None for n in stock):
                raise ValueError("unreached threshold")
        else:
            required = needed(stock)
            mass = sum(n << t for t, n in enumerate(stock))
            if (
                required is None
                or required != gap
                or not LIMITS["W"] <= mass <= game["live_mass"]
                or k == "crossing"
                and mass >= LIMITS["W"] + (1 << (SPAWN - 1))
            ):
                raise ValueError("invalid live inventory")
        extra[k + "_need"] = gap
    if first is None:
        if any(t is not None for t in (closest, held, pair)) or frames:
            raise ValueError("invalid ineligible episode")
    elif (
        closest is None
        or not first <= closest <= last
        or extra["closest_need"] > extra["crossing_need"]
        or (extra["closest_need"] == 0) != (held is not None)
        or held is not None
        and held != closest
        or (pair is None) != (frames == 0)
        or (extra["closest_need"] == 1 and pair != closest)
        or pair is not None
        and (
            not first <= pair <= last
            or not 1 <= frames <= last - pair + 1
            or birth is not None
            and pair + frames > birth
            or extra["closest_need"] > 1
        )
    ):
        raise ValueError("invalid time at a live milestone")
    return (
        game
        | extra
        | {
            "pair": pair,
            "frames": frames,
            "birth": birth,
            "parent_drop_lag": None if birth is None else birth - newer,
            "parent_tick_lag": None if birth is None else t3 - t2,
            "first": first,
            "held": held,
            "ending_items": sum(final),
        }
    )


def summary(rows):
    live = [g for g in rows if g["first"] is not None]
    paired = [g for g in rows if g["pair"] is not None]
    n = len(rows)
    out = {
        "games": n,
        "environment_seeds": len({g["seed"] for g in rows}),
        "score": mean(g["score"] for g in rows),
        "entered": mean(g["entered"] for g in rows),
        "remaining": mean(g["remaining"] for g in rows),
        "ending_items": mean(g["ending_items"] for g in rows),
        "eligible": len(live),
        "generated": sum(g["birth"] is not None for g in rows),
        "same_drop": sum(g["parent_drop_lag"] == 0 for g in rows),
        "next_tick": sum(g["parent_tick_lag"] == 1 for g in rows),
        "same_drop_next_tick": sum(
            g["parent_drop_lag"] == 0 and g["parent_tick_lag"] == 1 for g in rows
        ),
        "held": sum(g["held"] is not None for g in live),
        "pair_before_first": len(paired),
        "pair_then_birth": sum(g["birth"] is not None for g in paired),
        "pair_then_held": sum(g["held"] is not None for g in paired),
        "pair_no_birth_completed": sum(
            g["birth"] is None and g["termination_reason"] == "gameover" for g in paired
        ),
        "pair_frames": sum(g["frames"] for g in paired),
        "pair_median_frames": median(g["frames"] for g in paired) if paired else None,
        "eligible_seeds": len({g["seed"] for g in live}),
        "censored": sum(g["termination_reason"] != "gameover" for g in rows),
        "clears": sum(g["number_removed"] for g in rows),
    }
    for name in ("crossing", "closest"):
        values = [g[name + "_need"] for g in live]
        out[name + "_histogram"] = {
            str(k): v for k, v in sorted(Counter(values).items())
        }
        out[name + "_median"] = median(values) if values else None
    return out


def source(folder, label):
    data = read(folder / (label + ".json"))
    check_selection(label, data)
    path = folder / (label + "-games.csv")
    if label not in CLEAN or digest(path) != data["games_sha256"]:
        raise ValueError("unreleased panel or different CSV")
    with path.open(encoding="utf8", newline="") as src:
        rows = list(csv.DictReader(src))
    return data, reconstruct(data, rows)


def blocks(groups):
    for arm in sorted(groups):
        for seed in sorted(groups[arm]):
            yield arm, seed, groups[arm][seed]


def calculate(data, groups, records):
    """Reconstruct from the published counts alone, without raw replay access."""
    joined = {}
    index = iter(records)
    for arm, seed, block in blocks(groups):
        g = joined.setdefault(arm, {})
        g[seed] = []
        for row in block:
            item = next(index, None)
            if item is None:
                raise ValueError("missing inventory row")
            g[seed].append(combine(row, item))
    if next(index, None) is not None:
        raise ValueError("unexpected inventory row")
    all_rows = [g for arm in joined.values() for g in pooled(arm)]
    result = {"summary": summary(all_rows), "pairs": {}}
    for name, a, b in comparisons(joined):
        measures = {k: paired_games(a, b, k) for k in ("entered", "remaining")}
        score = data["pairs"][name]["effects"]["score"]
        for x, y, z in zip(
            measures["entered"]["per_train_seed"],
            measures["remaining"]["per_train_seed"],
            score["per_train_seed"],
            strict=True,
        ):
            if abs(x - y - z) > 1e-9:
                raise ValueError("score difference does not reconcile")
        result["pairs"][name] = measures
    if result["pairs"].keys() != data["pairs"].keys():
        raise ValueError("comparison set changed")
    result["arms"] = {arm: summary(pooled(rows)) for arm, rows in joined.items()}
    return result


def release(folder, out, label):
    profile = read(CLASSIC)
    if (
        tuple(profile["score_table"]) != SCORES
        or profile["maximum_type_rule"] != "remove"
    ):
        raise ValueError("different reward or maximum-type rule")
    data, groups = source(out, label)
    # The evaluated Mac profile is committed with LF. A local Windows
    # checkout of the same JSON can have CRLF. Preserve the producer's hash.
    profile_lf = hashlib.sha256(
        CLASSIC.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if data["profile"] not in (digest(CLASSIC), profile_lf):
        raise ValueError("the profile differs from the one used by the evaluated jobs")
    actor = {m["job"]: m["actor"] for m in data["models"]}
    rows = []
    for _, _, block in blocks(groups):
        job = block[0]["job"]
        rows.extend(observations(folder / job, block, actor[job]))
    result = calculate(data, groups, rows)
    path = out / (label + "-inventory.csv")
    export(path, table(tuple(rows[0]), rows))
    result.update(
        {
            "panel": label,
            "games_sha256": data["games_sha256"],
            "rows_sha256": digest(path),
            "profile": data["profile"],
            "credit_units": list(VALUE),
            "units_per_point": GOAL,
            "scope": "Descriptive only. Exact score equals entered credit minus credit on the final board. Closest counts use only live boards before a first clear, ignoring geography and new drops. A live melon pair is counted after a completed drop, before the first watermelon. Stage and locked panels are separate. Arm aliases must not be pooled.",
        }
    )
    export(path.with_suffix(".json"), result)
    print(label, result["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label", choices=CLEAN)
    p.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    p.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = p.parse_args()
    release(args.folder, args.out, args.label)
