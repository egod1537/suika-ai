"""Cross-check selected timing and dense NEXT tables against the prior 64 and 512 ledgers."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from perception.data.schemas import digest
from planning.long_horizon.public_records import export

from .next_bench import read
from .terminal_audit import WAITS, read_records
from .wall_audit import DISCOVERY

METHODS = ("orig", "even", "interval", "gaps")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def timing(archive, folder):
    played = read_records(archive / "terminal-grid.csv")
    selected = {s: q for (s, a), q in played.items() if a == q["final_action"]}
    pairs = read(folder / "terminal-pairs.json")
    old = {q["seed"]: q for q in pairs["rows"]}
    if (
        len(old) != 128
        or set(old) != set(selected)
        or pairs["files"]["terminal-grid.csv"] != digest(archive / "terminal-grid.csv")
    ):
        raise ValueError("different source losses")
    fixed = {s for s, q in old.items() if "second" in q}
    if any(not old[s]["replayed"] for s in fixed):
        raise ValueError("unverified fixed path")
    cases = {
        (seed, t): {} for seed, q in selected.items() for t in (0, 16) if q[f"live_{t}"]
    }
    path = archive / "early-next.csv"
    for line in csv_rows(path):
        x = {k: int(v) for k, v in line.items()}
        seed, t, b = x["seed"], x["first_wait"], x["b"]
        root = selected[seed]
        block = cases[seed, t]
        if (
            b in block
            or root["final_action"] != x["a"]
            or old[seed]["observed"] != x["a"]
            or x["preview"] != root["preview"]
            or root["live_28"]
            or x["points_0"] < root[f"points_{t}"]
        ):
            raise ValueError("incorrect early NEXT")
        for w in WAITS:
            if x[f"live_{w}"] not in (0, 1):
                raise ValueError("invalid survival label")
        for a, c in zip(WAITS, WAITS[1:]):
            l, r = x[f"live_{a}"], x[f"live_{c}"]
            p, q = x[f"points_{a}"], x[f"points_{c}"]
            if r > l or q < p or not l and q != p:
                raise ValueError("nonmonotone or post-terminal outcome")
        block[b] = x
    if any(set(v) != set(range(64)) for v in cases.values()):
        raise ValueError("incomplete early NEXT scan")
    stats = {}
    union = set(fixed)
    for t in (0, 16):
        boards = {s: row for (s, k), row in cases.items() if k == t}
        result = {}
        for w in WAITS:
            count_by_seed = {
                s: sum(q[f"live_{w}"] for q in row.values())
                for s, row in boards.items()
            }
            live = {s for s, n in count_by_seed.items() if n}
            result[str(w)] = dict(
                boards=len(live),
                bins=sum(count_by_seed.values()),
                single=sum(n == 1 for n in count_by_seed.values()),
                overlap_fixed=len(live & fixed),
                extra=sorted(live - fixed),
            )
            if w == 28:
                union.update(live)
        stats[str(t)] = dict(eligible=len(boards), outcomes=result)
    return dict(
        first_actions=len(old),
        trials=len(cases) * 64,
        fixed=len(fixed),
        stages=stats,
        any_witness=len(union),
        extra=sorted(union - fixed),
    )


def expand(parts):
    out = []
    for i, j, val in sorted(parts):
        if i != len(out) or j < i or j > 511 or val < -1:
            raise ValueError("gap, overlap, or invalid interval")
        out.extend([val] * (j - i + 1))
    if len(out) != 512:
        raise ValueError("partial NEXT grid")
    return out


def assess(scores, bins):
    if (
        len(scores) != 512
        or len(set(bins)) != 12
        or len(bins) != 12
        or not all(0 <= b < 512 for b in bins)
    ):
        raise ValueError("different NEXT budget")
    live = [scores[j] for j in bins if scores[j] != -1]
    return len(live), max(live, default=-1)


def dense(archive, folder):
    prev = read(folder / "reply-cases.json")
    children = {
        (q["index"], int(k)): r for q in prev["rows"] for k, r in q["children"].items()
    }
    if (
        sorted(q["index"] for q in prev["rows"]) != list(DISCOVERY)
        or len(children) != 128
    ):
        raise ValueError("changed nine roots")
    levels = defaultdict(list)
    for r in csv_rows(archive / "next-intervals.csv"):
        k = int(r["board"]), int(r["after_action"])
        levels[k].append((int(r["left"]), int(r["right"]), int(r["live_total"])))
    if set(levels) != set(children):
        raise ValueError("changed first move")
    choices = {}
    for r in csv_rows(archive / "next-candidates.csv"):
        k = int(r["board"]), int(r["after_action"]), r["rule"]
        if k in choices:
            raise ValueError("duplicate proposal list")
        choices[k] = r
    results = []
    uniform = {n: [] for n in (12, 16, 24, 32, 41, 64)}
    for k, row in sorted(children.items()):
        grid = expand(levels[k])
        for n, values in uniform.items():
            bins = [round(511 * i / (n - 1)) for i in range(n)]
            values.append((k[0], max(grid[i] for i in bins), max(grid)))
        live = sum(x != -1 for x in grid)
        outcome = {}
        for method in METHODS:
            r = choices.pop((*k, method))
            bins = list(map(int, r["bins"].split()))
            count, value = assess(grid, bins)
            measured = row["methods"][method]
            if (
                set(bins) != set(row["choices"][method])
                or int(r["live_replies"]) != count
                or int(r["best_live_total"]) != value
                or measured["live"] != count
                or measured["best"] != (value if count else None)
            ):
                raise ValueError("recorded 12-bin outcomes do not match the full grid")
            outcome[method] = dict(live=count, best=value if count else None)
        if "full" in row and (
            row["full"]["live"] != live or row["full"]["best"] != max(grid)
        ):
            raise ValueError("local complete scan disagrees")
        results.append(
            dict(
                board=k[0],
                first=k[1],
                live=live,
                best=max(grid) if live else None,
                n_best=grid.count(max(grid)) if live else 0,
                methods=outcome,
            )
        )
    if choices:
        raise ValueError("unexpected child")
    summary = {}
    for method in METHODS:
        subset = [r for r in results if r["live"]]
        summary[method] = dict(
            exact=sum(r["methods"][method]["best"] == r["best"] for r in subset),
            missed_live=sum(r["methods"][method]["live"] == 0 for r in subset),
            best_by_root={
                str(i): max(
                    (
                        r["methods"][method]["best"]
                        for r in subset
                        if r["board"] == i and r["methods"][method]["live"]
                    ),
                    default=None,
                )
                for i in DISCOVERY
            },
        )
    return dict(
        roots=len(DISCOVERY),
        children=len(results),
        full_trials=len(results) * 512,
        feasible=sum(r["live"] > 0 for r in results),
        methods=summary,
        rounded_uniform={
            str(n): dict(
                exact=sum(s == z and s >= 0 for i, s, z in values),
                missed_live=sum(s < 0 <= z for i, s, z in values),
                roots_exact=sum(
                    max(s for i, s, z in values if i == r)
                    == max(z for i, s, z in values if i == r)
                    for r in DISCOVERY
                ),
            )
            for n, values in uniform.items()
        },
        full_best_by_root={
            str(i): max(
                (r["best"] for r in results if r["board"] == i and r["live"]),
                default=None,
            )
            for i in DISCOVERY
        },
        rows=results,
    )


def run(archive, folder):
    return dict(
        timing=timing(archive, folder),
        dense=dense(archive, folder),
        files={
            p.name: digest(p)
            for p in (
                archive / "early-next.csv",
                archive / "terminal-grid.csv",
                archive / "next-intervals.csv",
                archive / "next-candidates.csv",
                folder / "terminal-pairs.json",
                folder / "reply-cases.json",
            )
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    report = run(args.archive, args.folder)
    export(args.output / "study-next.json", report)
    print(report["timing"])
    print({k: v for k, v in report["dense"].items() if k != "rows"})


if __name__ == "__main__":
    main()
