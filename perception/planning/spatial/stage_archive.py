"""Read-only Mac replay jobs for old validation panels and selected training games.

Only registered, content-addressed sources. No model is loaded. All matching
timestamps and the complete per-command duration history are checked even for
old Drop/Wait traces. Report stages at the boundary before the next drop.
"""

import argparse
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from experiment_runtime.contracts import digest_obj
from experiment_runtime.paths import ROOT, confined
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json
from planning.long_horizon.curves import identity, load_segment, read
from planning.long_horizon.evidence import JOB, NAME
from planning.long_horizon.protocol import FOLDER

from .drop_ancestry import summarize as ancestry_summary
from .futures import new_world
from .stage_replay import replay
from .stages import summarize
from .supports import support_summary

REGISTRY = FOLDER / "stage_sources.json"
WAIT = (3, 5, 13, 25, 50)


def commands(game, mode):
    """Check and group the executed commands until the next drop, including final waits."""
    if mode not in ("fixed_drop", "drop_wait"):
        raise ValueError("unknown timing mode")
    if "split" in game and (
        game["split"] != "val"
        or game["illegal"]
        or game["termination_reason"]
        not in ("gameover", "tick_limit", "drop_limit", "decision_limit")
    ):
        raise ValueError("expected ordinary validation")
    if "decisions" in game and len(game["actions"]) != game["decisions"]:
        raise ValueError("inconsistent command count")
    drops = []
    groups = []
    for a in game["actions"]:
        if type(a) is not int or a < 0:
            raise ValueError("invalid historical command")
        if a < 512:
            drops.append(a)
            groups.append([])
        elif (
            mode == "drop_wait"
            and groups
            and a - 512 < len(WAIT)
            and len(groups[-1]) < 2
        ):
            groups[-1].append(WAIT[a - 512])
        else:
            raise ValueError("illegal archived wait")
    flat = [v for part in groups for v in part]
    if (
        game.get("waits", flat) != flat
        or not drops
        or len(drops) != game.get("drops", len(drops))
    ):
        raise ValueError("changed wait schedule")
    q = dict(game, actions=drops)
    if "durations" in q:
        q["interval_ticks"] = q.pop("durations")
    return q, groups if mode == "drop_wait" else None


def highlights(data, job):
    spec = data["identity"]["spec"]
    if (
        data["job"] != job
        or data["format"] != "ppo-training-games-v1"
        or data["source"] != "on-policy"
        or data["action_mode"] != "sample"
        or spec["actions"] != 512
        or spec["hold_ticks"] != 16
    ):
        raise ValueError("unexpected training history")
    groups = {}
    for label, g in sorted(data["games"].items()):
        sha = g["sha256"]
        if (
            label not in ("peak", "first_top", "best_top")
            or sha != digest_obj({k: v for k, v in g.items() if k != "sha256"})
            or g["last_step"] - g["first_step"] + 1 != len(g["actions"])
        ):
            raise ValueError("corrupt selected trajectory")
        groups.setdefault(sha, dict(g, selection=[]))["selection"].append(label)
    return list(groups.values())


def load_ref(db, ref):
    from experiment_runtime.holdout import parent

    kind = ref["kind"]
    src, job = parent(db, ref["id"], kind, ref["sha256"])
    req = db.request(job)
    if job != ref["job"] or req.config_id != ref["config"]:
        raise ValueError("wrong replay parent")
    meta = read(confined(src.parent, "manifest.json"))
    env = meta["resolved"]["env"]
    mode = env["hold_mode"]
    if (
        meta["environment_sha256"] != digest(CLASSIC)
        or meta["request"]["job_id"] != job
        or env["drop_positions"] != 512
        or ref["mode"] != mode
        or (mode == "fixed_drop" and env["fixed_hold_ticks"] != ref["hold"])
        or (
            mode == "drop_wait"
            and (
                ref["hold"] != 0
                or tuple(env["wait_ticks"]) != WAIT
                or not env["arm_after_drop"]
                or env["max_consecutive_waits"] != 2
            )
        )
    ):
        raise ValueError("wrong Classic timing contract")
    x = read(src)
    if kind in ("scores", "reproduction"):
        batches = [(ref["source"], x)]
    elif kind == "training-games":
        batches = [("selected", highlights(x, job))]
    elif kind == "checkpoint-index":
        batches = []
        panels = [r for r in x["checkpoints"] if r["validation"]]
        for r in panels:
            f = confined(src.parent, f"val-{r['epoch']:04d}.json")
            if r["job_id"] != job or not r["valid"] or digest(f) != r["panel_sha"]:
                raise ValueError("changed stage checkpoint")
            rows = read(f)
            if len(rows) != 20 or any(
                q["model_version"] != r["checkpoint"] for q in rows
            ):
                raise ValueError("different checkpoint policy")
            batches.append(("final" if r == panels[-1] else "curve", rows))
    else:
        raise ValueError("unregistered source kind")
    if sum(len(rows) for _, rows in batches) != ref["n"]:
        raise ValueError("source size changed")
    for group, rows in batches:
        for i, game in enumerate(rows):
            if group != "selected" and (
                game.get("episode") != i or game.get("split") != "val"
            ):
                raise ValueError("validation row order")
            yield ref, group, game


def traces(plan):
    from experiment_runtime.store import Store

    if "rare" in plan:
        path = confined(ROOT, "maintenance/spatial-top-histories.json")
        if digest(path) != plan["rare"]:
            raise ValueError("changed selected training histories")
        rows = read(path)
        if len(rows) != 77 or len({r["trajectory"] for r in rows}) != 77:
            raise ValueError("unexpected selected training histories")
        for q in rows:
            yield (
                dict(
                    config="high-stage",
                    job=q["job"],
                    id=q["trajectory"],
                    mode="fixed_drop",
                    hold=16,
                ),
                "enriched",
                q,
            )
    with closing(Store(readonly=True)) as db:
        for ref in plan["refs"]:
            yield from load_ref(db, ref)


def summary(rows):
    groups = defaultdict(list)
    for q in rows:
        groups[q["group"]].append(q)
    return {
        k: dict(
            **summarize(v),
            supports=support_summary([s for r in v for s in r["supports"]]),
            ancestry=ancestry_summary(v) if k != "curve" else None,
        )
        for k, v in groups.items()
    }


def by_config(rows):
    """Stratify without pooling selected histories with ordinary validations."""
    records = defaultdict(list)
    for q in rows:
        records[(q["group"], q["config"])].append(q)
    return [
        dict(group=group, config=config, **summarize(group_rows))
        for (group, config), group_rows in sorted(records.items())
    ]


def run(c):
    plan = c.options["study"]["archive"]
    n = sum(q["n"] for q in plan["refs"]) + (77 if "rare" in plan else 0)
    if n != c.req.limits.max_episodes or not 1 <= n <= 10000:
        raise ValueError("unbudgeted stage replay")
    env, p = new_world()
    output = []
    streams = {}
    for i, (ref, group, original) in enumerate(traces(plan)):
        if c.stopping():
            raise InterruptedError
        c.progress("stage-replay", i, n, "games")
        q, waits = commands(original, ref["mode"])
        try:
            result = replay(
                env,
                p,
                q,
                hold=ref["hold"],
                waits=waits,
                save=group != "curve",
                trace_drops=group != "curve",
            )
        except ValueError as error:
            raise ValueError(f"replay failed {ref['job']} row {i}: {error}") from error
        tokens = result["tokens"]
        old = streams.get(q["seed"], [])
        if old[: len(tokens)] != tokens[: len(old)]:
            raise ValueError("shared token prefix changed")
        if len(tokens) > len(old):
            streams[q["seed"]] = tokens
        output.append(
            dict(
                **result["row"],
                entries=result["entries"],
                group=group,
                config=ref["config"],
                parent=ref["job"],
                artifact=ref["id"],
                mode=ref["mode"],
                hold=ref["hold"],
                selection=original.get("selection"),
                policy=original.get("model_version"),
                trajectory=original.get("sha256", original.get("trajectory")),
                episode=original.get("episode"),
            )
        )
    if len(output) != n:
        raise ValueError("incomplete replay")
    stats = summary(output)
    write_json(c.path / "stage-rows.json", output)
    c.output("stage-rows", "stage-rows.json")
    write_json(
        c.path / "stages.json",
        dict(
            profile=p.config_hash,
            archive=digest_obj(plan),
            groups=stats,
            by_config=by_config(output),
        ),
    )
    c.output("stage-metrics", "stages.json")
    return dict(
        episodes=n,
        groups={k: v["games"] for k, v in stats.items()},
        lookahead=0,
        stop_reason="completed",
    )


def pin(folder, job):
    if not JOB.fullmatch(job):
        raise ValueError("invalid job")
    path = folder / job
    rec, _ = identity(path)

    def ref(kind, n, group):
        item = rec["artifacts"][kind]
        if digest(path / item["path"]) != item["sha256"]:
            raise ValueError("changed stage source")
        return dict(
            job=job,
            id=item["id"],
            sha256=item["sha256"],
            kind=kind,
            config=rec["config"],
            n=n,
            mode="fixed_drop",
            hold=16,
            source=group,
        )

    if "reproduction" in rec["artifacts"]:
        return [ref("reproduction", 24, "s0")]
    seg = load_segment(path)
    records = highlights(read(path / "training-games.json"), job)
    return [
        ref("checkpoint-index", sum(map(len, seg["games"].values())), "curve"),
        ref("training-games", len(records), "selected"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--rare", action="store_true")
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    args = ap.parse_args()
    if not NAME.fullmatch(args.name) or len(set(args.jobs)) != len(args.jobs):
        raise ValueError("duplicate job or invalid batch name")
    x = read(REGISTRY) if REGISTRY.exists() else {}
    proposed = dict(refs=[r for j in args.jobs for r in pin(args.folder, j)])
    if args.rare:
        from experiment_runtime.strategy import TOP_HISTORY

        proposed["rare"] = TOP_HISTORY
    if args.name in x and x[args.name] != proposed:
        raise ValueError("changed stage batch")
    x[args.name] = proposed
    write_json(REGISTRY, x)
    print(
        args.name,
        len(proposed["refs"]),
        sum(r["n"] for r in proposed["refs"]),
        digest_obj(proposed),
    )


if __name__ == "__main__":
    main()
