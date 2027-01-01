"""Audit completed, read-only stage replays and release non-overlapping episode tables."""

import argparse
from collections import Counter
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest
from planning.long_horizon.curves import identity, profile, read
from planning.long_horizon.public_records import check_ids, export, subset, table

from .stage_archive import REGISTRY, by_config, summary
from .stages import TARGETS

KEYS = (
    "group",
    "config",
    "parent",
    "artifact",
    "policy",
    "episode",
    "seed",
    "mode",
    "hold",
    "score",
    "drops",
    "gameover",
    "first_cycle_mass",
    "live_mass",
    "live_through",
    "total_mass",
)


def check_rows(rows, plan, result):
    if (
        result["stop_reason"] != "completed"
        or result["lookahead"] != 0
        or len(rows) != result["episodes"]
        or Counter(q["group"] for q in rows) != result["groups"]
    ):
        raise ValueError("stage job incomplete")
    refs = {r["id"]: r for r in plan["refs"]}
    measured = Counter(r["artifact"] for r in rows if r["group"] != "enriched")
    rare = [q for q in rows if q["group"] == "enriched"]
    if (
        len(refs) != len(plan["refs"])
        or measured != {k: v["n"] for k, v in refs.items()}
        or len(rare) != (77 if "rare" in plan else 0)
        or any(r["trajectory"] != r["artifact"] for r in rare)
    ):
        raise ValueError("different stage inputs")
    for q in rows:
        if q["group"] != "enriched":
            ref = refs[q["artifact"]]
            if (
                q["parent"] != ref["job"]
                or any(q[k] != ref[k] for k in ("config", "mode", "hold"))
                or (
                    q["group"] != ref["source"]
                    and not (ref["source"] == "curve" and q["group"] == "final")
                )
            ):
                raise ValueError("wrong replay group")
        if (
            not 0 <= q["live_mass"] <= q["first_cycle_mass"] <= q["total_mass"]
            or not 0 <= q["live_through"] <= q["drops"]
            or not q["held"].keys()
            <= q["eligible"].keys()
            <= q["ready"].keys()
            <= TARGETS.keys()
            or any(
                q["eligible"][k] > t or t > q["live_through"]
                for k, t in q["held"].items()
            )
        ):
            raise ValueError("inconsistent live labels")


def read_archive(path):
    receipt, conf = identity(path)
    batch = receipt["config"].removeprefix("nm-spatial-stages-")
    plan = conf["archive"]
    if plan != read(REGISTRY).get(batch):
        raise ValueError("unregistered archive")
    files = {}
    for k in ("stage-rows", "stage-metrics", "result"):
        entry = receipt["artifacts"][k]
        file = path / entry["path"]
        if digest(file) != entry["sha256"]:
            raise ValueError("changed evidence")
        files[k] = read(file)
    rows = files["stage-rows"]
    stats = files["stage-metrics"]
    check_rows(rows, plan, files["result"]["result"])
    if (
        stats["archive"] != digest_obj(plan)
        or digest_obj(summary(rows)) != digest_obj(stats["groups"])
        or digest_obj(by_config(rows)) != digest_obj(stats["by_config"])
    ):
        raise ValueError("different group counts or rates")
    return (
        batch,
        rows,
        dict(
            **stats,
            job=receipt["job"],
            git=receipt["git"],
            cost=profile(path),
            inputs=receipt["artifacts"]["stage-rows"]["sha256"],
        ),
    )


def flatten(r):
    record = subset(r, KEYS)
    record.update(
        selection="|".join(r["selection"] or []),
        births=len(r["births"]),
        first_birth=next(iter(r["births"]), None),
        clears=len(r["clears"]),
        first_clear=next(iter(r["clears"]), None),
    )
    for key in ("ready", "eligible", "held"):
        record.update({name + "_" + key: r[key].get(name) for name in TARGETS})
    return record


def publish(folder, ids, out):
    check_ids(ids)
    seen = set()
    for j in ids:
        batch, rows, report = read_archive(folder / j)
        for row in rows:
            key = (
                row["parent"],
                row["artifact"],
                row["policy"],
                row["episode"],
                row["seed"],
            )
            if key in seen:
                raise ValueError("duplicate recorded replay")
            seen.add(key)
        public = [flatten(r) for r in rows]
        dest = out / f"stages-{batch}.csv"
        export(dest, table(tuple(public[0]), public))
        export(out / f"stages-{batch}.json", dict(**report, rows_sha256=digest(dest)))
        print(batch, {k: v["games"] for k, v in report["groups"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs", nargs="+")
    cli.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    cli.add_argument("--out", type=Path, default=Path("../docs/research/v01"))
    args = cli.parse_args()
    publish(args.folder, args.jobs, args.out)
