"""VX02 retrospective control. Align all five observed branches at fixed ticks."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, table
from planning.long_horizon.statistics import paired

from .next_bench import read
from .nudge import SIDES, read_handoff

NAMES = SIDES + ("wait",)
FIELDS = (
    "seed",
    "turn",
    "side",
    "action",
    "end_tick",
    "end_score",
    "pair_tick",
    "dead_tick",
    "points_53",
    "points_80",
)
OPTIONAL = ("action", "end_tick", "end_score", "pair_tick", "dead_tick")


def parse(path):
    with path.open(encoding="utf8", newline="") as f:
        src = csv.DictReader(f)
        if tuple(src.fieldnames) != FIELDS:
            raise ValueError("timing schema")
        return [
            {
                k: v if k == "side" else None if k in OPTIONAL and not v else int(v)
                for k, v in r.items()
            }
            for r in src
        ]


def collect(rows, source=None):
    groups = defaultdict(dict)
    for q in rows:
        seed = q["seed"]
        side = q["side"]
        pair = q["pair_tick"]
        dead = q["dead_tick"]
        end = q["end_tick"]
        if (
            side not in NAMES
            or side in groups[seed]
            or q["turn"] < 100
            or not 0 <= q["points_53"] <= q["points_80"]
            or any(t is not None and not 1 <= t <= 80 for t in (pair, dead))
            or (pair and dead and pair > dead)
            or (dead and dead <= 53 and q["points_53"] != q["points_80"])
        ):
            raise ValueError("invalid common-time observation")
        if side == "wait":
            if any(q[k] is not None for k in ("action", "end_tick", "end_score")):
                raise ValueError("wait is not a drop")
        else:
            if (
                end is None
                or not 1 <= end <= 80
                or (dead and end > dead)
                or q["action"] not in range(64)
                or q["end_score"] is None
                or not 0 <= q["end_score"] <= q["points_80"]
                or (end - 53) * (q["end_score"] - q["points_53"]) < 0
            ):
                raise ValueError("invalid drop time")
        if source is not None:
            if seed not in source or q["turn"] != source[seed]["turn"]:
                raise ValueError("different root")
            if side != "wait":
                v = source[seed]["trials"][side]
                if (
                    q["action"] != v["action"]
                    or q["end_score"] != v["score"]
                    or int((pair or 81) <= end) != v["pair"]
                    or int((dead or 81) <= end) != v["dead"]
                ):
                    raise ValueError("changed 64-bin result")
        groups[seed][side] = q
    if (
        not groups
        or source is not None
        and groups.keys() != source.keys()
        or any(
            set(g) != set(NAMES) or len({r["turn"] for r in g.values()}) != 1
            for g in groups.values()
        )
    ):
        raise ValueError("missing matched branch")
    return list(groups.values())


def at(g, t):
    hit = int((g["pair_tick"] or 81) <= t)
    live = int((g["dead_tick"] or 81) > t)
    return dict(pair=hit, live=live, alive_pair=live * hit, points=g[f"points_{t}"])


def compare(data, t):
    a = {s: [at(r[s], t) for r in data] for s in NAMES}
    total = {s: {k: sum(row[k] for row in obs) for k in obs[0]} for s, obs in a.items()}
    contrasts = {}
    for base in ("wait", "far", "center"):
        contrast = {}
        for key in total[base]:
            diff = paired([v[key] for v in a[base]], [v[key] for v in a["outer"]])
            contrast[key] = {k: diff[k] for k in ("delta", "ci", "wins", "ties")}
            contrast[key]["losses"] = len(data) - diff["wins"] - diff["ties"]
        common = [
            (r[base]["pair_tick"], r["outer"]["pair_tick"])
            for r in data
            if all((r[s]["pair_tick"] or 81) <= t for s in (base, "outer"))
        ]
        contrast["shared_pairs"] = dict(
            n=len(common),
            earlier=sum(y < x for x, y in common),
            tied=sum(y == x for x, y in common),
            later=sum(y > x for x, y in common),
        )
        contrasts[base] = contrast
    return dict(n=len(data), total=total, outer_minus=contrasts)


def run(archive, out):
    original = archive / "nudge.csv"
    more = archive / "nudge-time.csv"
    source = read_handoff(original, [q["radius"] for q in read(CLASSIC)["tokens"]])
    if len(source) != 251 or read(out / "vx02.json")["previous"]["source"] != digest(
        original
    ):
        raise ValueError("different development sample")
    rows = parse(more)
    groups = collect(rows, source)
    timings = {str(t): compare(groups, t) for t in (53, 80)}
    file = out / "vx02-time.csv"
    export(file, table(FIELDS, rows))
    export(
        out / "vx02-time.json",
        dict(
            id="VX02",
            timings=timings,
            original=digest(original),
            source=digest(more),
            rows_sha256=digest(file),
            scope="Development reanalysis on the original 251 episodes only. Wait has no drop.",
        ),
    )
    for t, v in timings.items():
        print(t, v["total"], v["outer_minus"]["wait"]["shared_pairs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    a = cli.parse_args()
    run(a.archive, a.out)
