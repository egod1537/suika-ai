"""Account for the material in four selected, replay-verified trajectories.

Use the full turn-level event ledger, never a sampled frame as the end of a
decision. No aim, rollout policy or timing settings are estimated from these.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.training_exposure import prefixes

from .replay_frames import grid_peak, load
from .score_balance import SCORES, check, needed
from .stages import LIMITS

KINDS = ("training", "search", "grid", "selected")


def to_clear(counts):
    """Given one watermelon, form another from this stock, then clear them."""
    if not counts[10]:
        return None
    left = list(counts)
    left[10] -= 1
    cost = needed(left)
    return cost + 1 if cost is not None else None


def ledger(kind, inputs, events):
    """One fruit per turn. All cases here ended by loss."""
    incoming = [0] * 5
    stock = [0] * 11
    score = clears = merges = 0
    rows = []
    for t, token in enumerate(inputs, 1):
        if token not in range(5):
            raise ValueError("invalid observed fruit")
        incoming[token] += 1
        stock[token] += 1
        ranks = events.get(t, [])
        for k in ranks:
            if k not in range(11) or stock[k] < 2:
                raise ValueError("insufficient stock")
            stock[k] -= 2
            if k == 10:
                clears += 1
            else:
                stock[k + 1] += 1
            merges += 1
            score += SCORES[k]
        total = sum(v << i for i, v in enumerate(incoming))
        check(incoming, stock, score=score, clears=clears, merges=merges, mass=total)
        mass = sum(v << i for i, v in enumerate(stock))
        if total != mass + LIMITS["WW"] * clears:
            raise ValueError("mass changed")
        rows.append(
            {
                "kind": kind,
                "turn": t,
                "token": token,
                "inputs_merged": " ".join(map(str, ranks)),
                "score": score,
                "live": int(t < len(inputs)),
                "mass": mass,
                "clears": clears,
                **{f"n{i}": v for i, v in enumerate(stock)},
                "merges_to_clear": to_clear(stock),
            }
        )
    if not rows or not set(events) <= set(range(1, len(rows) + 1)):
        raise ValueError("event outside game")
    return rows


def audit(data):
    seen = {}
    for f in data["frames"]:
        if seen.setdefault(f["turn"], f["token"]) != f["token"]:
            raise ValueError("changing token")
    if (
        list(seen) != list(range(1, data["drops"] + 1))
        or not data["frames"][-1]["ended"]
    ):
        raise ValueError("missing turn or final state")
    events = defaultdict(list)
    for e in data["events"]:
        if e["gain"] != SCORES[e["rank"]]:
            raise ValueError("incorrect merge score")
        events[e["turn"]].append(e["rank"])
    rows = ledger(data["kind"], list(seen.values()), events)
    final = Counter(ball[0] for ball in data["frames"][-1]["balls"])
    if (
        data["score"] != rows[-1]["score"]
        or data["clears"] != [e["turn"] for e in data["events"] if e["rank"] == 10]
        or any(final[i] != rows[-1][f"n{i}"] for i in range(11))
    ):
        raise ValueError("terminal stock disagrees")
    return rows


def summarize(rows):
    # First cycle only. A position at the end of the loss cannot be acted upon.
    live = [r for r in rows if r["live"] and not r["clears"]]
    return {
        "first_live_watermelon": next((r["turn"] for r in live if r["n10"]), None),
        "first_live_pair": next(
            (r["turn"] for r in live if r["n10"] and r["n9"]), None
        ),
        "max_live_mass": max((r["mass"] for r in live), default=0),
        "at_least_2048": [
            [r["turn"], r["mass"], r["merges_to_clear"]]
            for r in live
            if r["mass"] >= LIMITS["WW"]
        ],
        "first_clear": next((r["turn"] for r in rows if r["clears"]), None),
        "points": rows[-1]["score"],
        "turns": len(rows),
    }


def material_grid(path, exe, peak):
    bins, best = grid_peak(path)
    if (
        peak["source_sha"] != best["source_sha"]
        or peak["actions"] != bins
        or peak["score"] != best["score"]
        or peak["drops"] != len(best["actions"])
    ):
        raise ValueError("not the peak grid replay")
    with path.open(encoding="utf8", newline="") as stream:
        games = [{**q, "drops": int(q["turns"])} for q in csv.DictReader(stream)]
    rows = []
    for q, (mass, before, w, wm, ww) in zip(games, prefixes(exe, games), strict=True):
        if q["clear"] or (
            q["birth"] and not (w and w <= int(q["birth"].split()[0]) <= q["drops"])
        ):
            raise ValueError("unexpected clear or impossible birth")
        rows.append(
            {k: int(q[k]) for k in ("seed", "bins", "depth", "drops", "score")}
            | {
                "first_watermelon": int(q["birth"].split()[0]) if q["birth"] else None,
                "total_mass": mass,
                "live_mass": before,
                "W_drop": w or None,
                "WM_drop": wm or None,
                "WW_drop": ww or None,
            }
        )
    return rows


def publish(folder, grid_path, exe, out):
    reports = {}
    rows = []
    for kind in KINDS:
        d = load(folder / (kind + ".json.gz"))
        if kind != d["kind"]:
            raise ValueError("different footage")
        game = audit(d)
        rows.extend(game)
        reports[kind] = summarize(game) | {
            k: d[k]
            for k in (
                "profile",
                "trajectory",
                "label",
                "hold",
                "actions",
                "source_sha",
                "ticks",
            )
        }
        if kind == "grid":
            grid = material_grid(grid_path, exe, d)
    files = {}
    for name, values in [("case-stock", rows), ("grid-material", grid)]:
        target = out / (name + ".csv")
        export(target, table(tuple(values[0]), values))
        files[target.name] = digest(target)
    export(
        out / "case-stock.json",
        {
            "cases": reports,
            "files": files,
            "method": "Selected trajectories. Turn-end stock from merge events. One existing watermelon is reserved and the fewest additional merges to clear are counted with no new inputs or position constraints. Terminal boards have no further actions. Grid material uses only observed drop counts.",
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("grid", type=Path)
    ap.add_argument("executable", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/film"))
    ap.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    publish(args.folder, args.grid, args.executable.resolve(strict=True), args.out)
