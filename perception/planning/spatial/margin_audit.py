"""Neighbor sensitivity without retraining or changing the recorded policy.

Compare 64-bin predicted margins against observed results. The separate
512-bin loss-only diagnostic uses observed +16 neighbors, then measures +55.
The latter does not reproduce a two-drop planner or its original probe cost.
"""

import argparse
import base64
import json
from collections import Counter
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export
from planning.long_horizon.statistics import cluster_mean

from .next_bench import read
from .stage_replay import csv_rows
from .terminal_audit import read_records, view


def last_codes(archive):
    actual = read_records(archive / "terminal-grid.csv")
    predicted = read_records(archive / "terminal-predictions.csv")
    table = Counter()
    ending = {}
    if set(actual) != set(predicted) or len(actual) != 8192:
        raise ValueError("unmatched last actions")
    for (seed, a), v in actual.items():
        code = sum(
            (1 - predicted[seed, b]["predicted_live"]) << (b - a + 1)
            for b in range(max(0, a - 1), min(a + 2, 64))
        )
        if v["final_action"] == a:
            ending[seed] = code
        if predicted[seed, a]["expanded"]:
            if code & 2:
                raise ValueError("center predicted lost")
            key = "edge" if code else "stable"
            table[key] += 1
            table[key + "_live"] += v["live_28"]
    return ending, dict(table)


def check_log(record, source):
    codes = [int(c) for c in record["codes"]]
    flags = {x["turn"]: x for x in record["flags"]}
    original = base64.b64decode(source["actions_b64"], validate=True)
    if (
        len(flags) != len(record["flags"])
        or len(codes) != int(source["turns"])
        or len(original) != len(codes)
        or record["score"] != int(source["score"])
        or not codes
    ):
        raise ValueError("changed history")
    rows = []
    misses = 0
    for turn, (code, action) in enumerate(zip(codes, original, strict=True), 1):
        if (
            code > 7
            or action >= 64
            or (action == 0 and code & 1)
            or (action == 63 and code & 4)
        ):
            raise ValueError("invalid neighbor mask")
        final = turn == len(codes)
        misses += bool(code & 2) != final
        if not code or code & 2:
            continue
        if turn not in flags:
            raise ValueError("missing edge trial")
        q = flags.pop(turn)
        if (
            q["a"] != action
            or q["next_ok"] not in (0, 1)
            or any(not 0 <= q[k] < 64 for k in ("b", "proposal", "next_proposal"))
        ):
            raise ValueError("different action")
        if q["a"] == q["proposal"]:
            if q["b"] != q["next_proposal"] or "outcomes" in q:
                raise ValueError("changed tied reply")
            continue
        l1, l2, x, y, r1, r2, u, v = q["outcomes"]
        if (
            l1 == final
            or not 0 <= l2 <= l1 <= 1
            or not 0 <= r2 <= r1 <= 1
            or not 0 <= x <= y
            or not 0 <= u <= v
            or (not l1 and y != x)
            or (not r1 and v != u)
        ):
            raise ValueError("impossible paired outcome")
        rows.append(dict(seed=record["seed"], last=final, code=code, **q))
    if flags or misses != int(source["mistakes"]):
        raise ValueError("inconsistent prediction errors")
    return rows, sum((a > 0) + (a < 63) for a in original)


def contrast(rows):
    keys = [r["seed"] for r in rows]
    result = dict(
        changed=len(rows), episodes=len(set(keys)), final=sum(q["last"] for q in rows)
    )
    for i, k in enumerate(("one_live", "two_live", "one_points", "two_points")):
        pairs = [(q["outcomes"][i], q["outcomes"][i + 4]) for q in rows]
        result[k] = dict(
            before=sum(a for a, b in pairs),
            after=sum(b for a, b in pairs),
            gains=sum(a < b for a, b in pairs),
            losses=sum(a > b for a, b in pairs),
            delta=cluster_mean(keys, [b - a for a, b in pairs]),
        )
    return result


def archived(archive, panel):
    path = archive / f"margins-{panel}.jsonl"
    csv = archive / ("budget.csv" if panel == "fresh" else "scores.csv")
    key = "3:w1/11/28" if panel == "wide" else "3:w1/7/28"
    games = {seed: q for (k, seed), q in csv_rows(csv).items() if k == key}
    endings, expanded = last_codes(archive) if panel == "base" else (None, None)
    rows = []
    turns = triggered = probes = 0
    for line in path.read_bytes().splitlines():
        item = json.loads(line)
        seed = item["seed"]
        if seed not in games or endings and endings[seed] != int(item["codes"][-1]):
            raise ValueError("different seed or last margin")
        block, n = check_log(item, games.pop(seed))
        rows += block
        probes += n
        turns += len(item["codes"])
        triggered += len(item["flags"])
    if games or len(path.read_bytes().splitlines()) != 128:
        raise ValueError("incomplete experiment")
    result = dict(
        panel=panel,
        tag=key,
        turns=turns,
        extra_neighbors=probes,
        triggered=triggered,
        candidates_at_loss=expanded,
        rerank=contrast(rows),
        gated=contrast([r for r in rows if r["next_ok"]]),
        no_next=contrast([r for r in rows if not r["next_ok"]]),
        rows=rows,
        files={p.name: digest(p) for p in (path, csv)},
    )
    return result


def select(grid, method, d):
    """Choose by +16 only. Keep the original winner if no stable alternative exists."""
    n = len(grid)
    if (
        n != 512
        or d not in (1, 8)
        or [q["trial_action"] for q in grid] != list(range(n))
    ):
        raise ValueError("full ordered 512-bin grid required")
    candidates = [i for i, r in enumerate(grid) if r[method]]
    if len(candidates) != 16:
        raise ValueError("16 first actions required")
    live = [a for a in candidates if grid[a]["live_16"]]

    def pick(arms):
        return max(arms, key=lambda a: (grid[a]["points_16"], -a)) if arms else None

    probes = set()

    def safe(a):
        neighbors = [i for i in (a - d, a + d) if 0 <= i < n]
        probes.update(neighbors)
        return all(grid[b]["live_16"] for b in neighbors)

    a = pick(live)
    if a is None or safe(a):
        b = a
    else:
        b = pick([i for i in live if safe(i)] or live)
    return a, b, len(probes - set(candidates))


def terminal(folder):
    paths = [folder / "terminal-512" / f"{i:03}.json" for i in range(128)]
    results = {}
    seen = set()
    grids = []
    for path in paths:
        item = read(path)
        if item.pop("sha") != digest_obj(item):
            raise ValueError("changed terminal record")
        meta = view(item["rows"], 512, 16)
        if meta["seed"] in seen:
            raise ValueError("duplicate loss")
        seen.add(meta["seed"])
        grids.append((meta["seed"], item["rows"]))
    for method in ("plain16", "reserve16", "uniform16"):
        for d in (1, 8):
            rows = []
            probes = eligible = before = after = 0
            for seed, grid in grids:
                a, b, n = select(grid, method, d)
                probes += n
                if a is None:
                    continue
                eligible += 1
                before += grid[a]["live_55"]
                after += grid[b]["live_55"]
                if a != b:
                    rows.append(
                        dict(
                            seed=seed,
                            old=a,
                            new=b,
                            outcomes=[
                                [
                                    grid[j][k]
                                    for k in (
                                        "points_16",
                                        "live_28",
                                        "points_28",
                                        "live_55",
                                        "points_55",
                                    )
                                ]
                                for j in (a, b)
                            ],
                        )
                    )
            results[f"{method}-{d}"] = dict(
                eligible=eligible,
                probes=probes,
                before=before,
                after=after,
                changes=rows,
            )
    return dict(
        games=len(grids), source=digest_obj([digest(p) for p in paths]), results=results
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel", choices=["base", "fresh", "wide", "terminal"])
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    args = ap.parse_args()
    if args.panel == "terminal":
        report = terminal(args.folder)
    else:
        report = archived(args.archive, args.panel)
        print(report["candidates_at_loss"], report["gated"])
    export(args.output / f"margins-{args.panel}.json", report)


if __name__ == "__main__":
    main()
