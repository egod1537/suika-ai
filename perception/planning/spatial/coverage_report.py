"""Report observed survival windows and changes to sampled contact coverage."""

import argparse
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.public_records import export, subset, table

from . import margin_audit, moving_audit, terminal_grid, wall_audit
from .moving_centers import LAGS
from .next_bench import read
from .terminal_audit import WAITS
from .terminal_followup import POOLS


def ranges(indices):
    """Compact, inclusive bin ranges, empty when a board has no surviving bin."""
    out = []
    for i in indices:
        if i not in range(512) or out and i <= out[-1][1]:
            raise ValueError("unordered bins")
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return " ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def describe_grid(ref, rows):
    q = rows[ref["action"]]
    if not q["original"] or (q["turn"], q["seed"]) != (ref["turn"], ref["seed"]):
        raise ValueError("changed loss")
    line = dict(
        **subset(ref, ("index", "seed", "turn", "action", "speed")),
        current=q["current"],
        preview=q["preview"],
    )
    for tag in POOLS:
        candidates = [i for i, r in enumerate(rows) if r[tag]]
        if len(candidates) != 16:
            raise ValueError("unexpected width")
        line[tag + "_bins"] = ranges(candidates)
    previous = set(range(512))
    for t in WAITS:
        alive = [i for i, r in enumerate(rows) if r[f"live_{t}"]]
        trial = ref["trials"][str(t)]
        if (
            not set(alive) <= previous
            or trial["live"] != len(alive)
            or t == 16
            and q["live_16"]
        ):
            raise ValueError("revival or inconsistent loss")
        previous = set(alive)
        line[f"bins_{t}"] = ranges(alive)
        for name, count in trial.items():
            line[f"{name}_{t}"] = count
    return line


def moving_rows(name, rows):
    for r in rows:
        for node in [r["root"], *r["children"]]:
            target = node["target"]
            row = dict(
                panel=name,
                index=r["index"],
                episode=r["episode"],
                first=node["first"],
                parent=node.get("parent"),
                kind=target[0] if target else None,
                vx=target[3] if target else None,
                audit_calls=node["extra_calls"],
            )
            for mode in ("base", *map(str, LAGS)):
                for metric in ("best", "live", "positive", "added", "removed"):
                    row[f"{metric}_{mode}"] = node["stats"][mode].get(metric)
            yield row


def wall_rows(rows):
    for r in rows:
        for node in r["children"]:
            target = node["target"]
            result = dict(
                index=r["index"],
                episode=r["episode"],
                first=node["first"],
                gain=node["gain"],
                reason=target["reason"] if target else "no_pair",
            )
            for key in ("base", "wall"):
                result[key + "_live"] = node[key]["live"]
                result[key + "_score"] = node[key]["score"]
            for key in ("new", "old"):
                for k in (
                    "action",
                    "old_count",
                    "old_points",
                    "raw",
                    "terminal",
                    "ticks",
                ):
                    result[key + "_" + k] = node.get(key, {}).get(k)
            yield result


def write_rows(out, name, items):
    rows = list(items)
    dest = out / (name + ".csv")
    export(dest, table(tuple(rows[0]), rows))
    return digest(dest)


def terminal(folder, out):
    ref = read(folder / "terminal-512-128.json")
    rows = ref["rows"]
    if len(rows) != 128 or digest_obj(terminal_grid.summarize(rows)) != digest_obj(
        ref["summary"]
    ):
        raise ValueError("terminal measurements changed")
    archive = read(folder / "motion-probe-128.json")
    data = []
    for i, board in enumerate(rows):
        path = folder / "terminal-512" / f"{i:03}.json"
        if not path.is_file() or board != terminal_grid.checked(
            (folder, i, archive["contract"], ref["contract"])
        ):
            raise ValueError("missing terminal measurement")
        data.append(describe_grid(board, read(path)["rows"]))
    margins = read(out / "margins-terminal.json")
    if margins != margin_audit.terminal(folder):
        raise ValueError("different adjacency measurements")
    sha = write_rows(out, "terminal-512", data)
    export(
        out / "terminal-512.json",
        dict(
            **subset(ref, ("contract", "summary")),
            rows_sha256=sha,
            margins_sha256=digest(out / "margins-terminal.json"),
            hold=16,
            bins=512,
            scope="128 selected losses at +16. Bin runs are inclusive. Longer holds use the same action and no further drop.",
        ),
    )
    return [(q["index"], q["seed"]) for q in rows]


def validate_panel(items, ids, stage):
    rows = items["rows"]
    if (
        [(r["index"], r["episode"]) for r in rows] != ids
        or any(bool(r["children"]) for r in rows)
        and stage == "terminal"
        or digest_obj(moving_audit.summary(rows)) != digest_obj(items["summary"])
    ):
        raise ValueError("wrong moving-center panel")


def publish(folder, out):
    bank = read(folder / "snapshots.json")
    if len(bank) != 1000:
        raise ValueError("expected entire bank")
    dev = [(r["index"], r["episode_seed"]) for r in bank if r["split"] != "test"]
    if len(dev) != 840 or len({e for _, e in dev}) != 210:
        raise ValueError("changed split")
    final = terminal(folder, out)
    estimates = {}
    public = []
    for name, ids, count in (("dev", dev, 1000), ("terminal", final, 128)):
        data = read(folder / f"moving-{name}-0-{count}.json")
        validate_panel(data, ids, name)
        estimates[name] = data["summary"]
        public.extend(moving_rows(name, data["rows"]))
    exposed, omitted = wall_audit.partition(bank)
    wall = read(folder / "wall-1000.json")
    if (
        wall["excluded"] != len(omitted)
        or tuple(wall["discovery"]) != wall_audit.DISCOVERY
        or [(q["index"], q["episode"]) for q in wall["rows"]]
        != [(q["index"], q["episode_seed"]) for q in exposed]
        or digest_obj(wall_audit.summary(wall["rows"])) != digest_obj(wall["summary"])
    ):
        raise ValueError("different wall comparison")
    moving_sha = write_rows(out, "moving-centers", public)
    wall_sha = write_rows(out, "wall-probes", wall_rows(wall["rows"]))
    export(
        out / "coverage.json",
        dict(
            moving=estimates,
            wall={k: v for k, v in wall.items() if k != "rows"},
            moving_sha256=moving_sha,
            wall_sha256=wall_sha,
            scope="Diagnostic only. The original NEXT1 shortlist is held fixed for child comparisons. Each proposed list has the same size. Surviving maxima do not establish future policy performance.",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = cli.parse_args()
    publish(args.folder, args.out)
