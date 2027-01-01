"""Experiment view of the existing registry, queue and run ledger. No second runner."""

import argparse
import json
import uuid

from .contracts import Selection
from .paths import ROOT, revision, run_dir
from .profiles import RECIPES, input_kinds, plan
from .service import call
from .store import Store
from .studies import fingerprint
from .worker import read


def trial_inputs(opts, recipe):
    kind = recipe["options"]["study"]["experiment"]["kind"]
    seeds = opts.train_seeds if kind in ("ppo", "imitation") else None
    seeds = seeds or [recipe["seed"]]
    checkpoints = getattr(opts, "checkpoint_ids", None)
    if not checkpoints:
        return [(s, opts.checkpoint_id) for s in seeds]
    if (
        "checkpoint" not in input_kinds(recipe)
        or opts.checkpoint_id
        or len(checkpoints) != len(set(checkpoints))
        or len(checkpoints) > 32
    ):
        raise ValueError("expected distinct, applicable checkpoint IDs")
    if kind in ("actor", "response") and not opts.train_seeds:
        # Same fixed evaluation cohort for every submitted policy.
        return [(recipe["seed"], x) for x in checkpoints]
    if kind == "ppo" and len(seeds) == len(checkpoints) == len(set(seeds)):
        # Match the PPO or BC parent to the corresponding training seed.
        return list(zip(seeds, checkpoints, strict=True))
    raise ValueError(
        "require one parent per distinct training seed, or one fixed evaluation cohort"
    )


def preview(opts, sha):
    items = []
    for name in opts.matrix:
        recipe = RECIPES.get(name)
        if not recipe or "study" not in recipe["options"]:
            raise ValueError(f"unknown study {name}")
        study = recipe["options"]["study"]
        spec = study["experiment"]
        required = input_kinds(recipe)
        for seed, parent in trial_inputs(opts, recipe):
            missing = []
            slots = {}
            for slot in required:
                key = slot + "_id"
                value = parent if slot == "checkpoint" else getattr(opts, key)
                if value is None:
                    missing.append(required[slot])
                slots[key] = value or "pending"
            selection = Selection(
                config_id=name,
                idempotency_key=uuid.uuid4().hex,
                seed=seed,
                depends_on=opts.after,
                **slots,
            )
            req = plan(selection, "cli", sha, "preview")
            eta = (
                min(
                    spec["seconds"],
                    int(
                        spec.get("budget", 0)
                        / study["resources"]["estimated_decisions_s"]
                    )
                    + 1,
                )
                if spec.get("budget")
                else None
            )
            items.append(
                dict(
                    config_id=name,
                    seed=seed,
                    changes=spec.get("changes"),
                    stage=spec["stage"],
                    split=spec["split"],
                    limits=req.limits.model_dump(),
                    resources=req.resources.model_dump(),
                    required_inputs=required,
                    input_ids=slots,
                    missing=missing,
                    config_hash=req.config_hash,
                    depends_on=req.depends_on,
                    decision_time_estimate_s=eta,
                    request=selection.model_dump(),
                )
            )
    if len(items) > 32:
        raise ValueError("split the plan into at most 32 jobs")
    if len(
        {
            (i["config_id"], i["seed"], i["input_ids"].get("checkpoint_id"))
            for i in items
        }
    ) != len(items):
        raise ValueError("duplicate trial")
    return dict(
        count=len(items),
        git=sha,
        runs=str(ROOT / "runs"),
        serialized=True,
        max_seconds=sum(x["limits"]["max_wall_seconds"] for x in items),
        peak_rss_bytes=max(x["resources"]["estimated_rss_bytes"] for x in items),
        disk_bytes=sum(x["resources"]["estimated_disk_bytes"] for x in items),
        items=items,
    )


def summarize(db, j):
    req = db.request(j)
    d = run_dir(j)
    m = read(d / "manifest.json")
    if not m or m["fingerprint"] != fingerprint(req):
        raise ValueError("run does not have an intact experiment manifest")
    return dict(
        id=j,
        state=db.job(j)["state"],
        fingerprint=m["fingerprint"],
        config_id=req.config_id,
        seed=req.seed,
        experiment=m["resolved"]["experiment"],
        result=read(d / "result.json"),
        failure=read(d / "failure.json"),
        artifacts=db.artifacts(j),
    )


def main(argv):
    p = argparse.ArgumentParser(prog="experiment_runtime experiments")
    commands = p.add_subparsers(dest="action", required=True)
    for action in ("plan", "run"):
        q = commands.add_parser(action)
        q.add_argument("--matrix", nargs="+", required=True)
        q.add_argument("--train-seeds", nargs="+", type=int)
        q.add_argument("--after", nargs="+", default=[])
        inputs = q.add_mutually_exclusive_group()
        inputs.add_argument("--checkpoint-id")
        inputs.add_argument(
            "--checkpoint-ids",
            nargs="+",
            help="evaluate several sealed actors, or pair one parent to each --train-seeds entry",
        )
        q.add_argument("--dataset-id")
        q.add_argument("--dry-run", action="store_true")
    q = commands.add_parser("freeze")
    q.add_argument("--validation", required=True)
    q = commands.add_parser("report")
    q.add_argument("--run", required=True)
    q = commands.add_parser("ledger")
    q.add_argument("--runs", required=True, nargs="+")
    q = commands.add_parser("resources")
    q.add_argument("--runs", required=True, nargs="+")
    q = commands.add_parser("select")
    q.add_argument("--runs", required=True, nargs="+")
    q = commands.add_parser("motion-compare")
    q.add_argument("--runs", required=True, nargs="+")
    q.add_argument(
        "--methods",
        nargs="+",
        choices=("cnn", "track", "difference", "fit4", "fit8", "direct"),
    )
    q = commands.add_parser("sensitivity")
    q.add_argument("--runs", required=True, nargs=2, metavar=("CLEAN", "NOISY"))
    q.set_defaults(split="val")
    q = commands.add_parser("compare")
    q.add_argument("--runs", required=True, nargs="+")
    q.add_argument("--split", choices=("val", "test_locked", "stress"), default="val")
    opts = p.parse_args(argv)
    if opts.action in (
        "report",
        "compare",
        "sensitivity",
        "select",
        "motion-compare",
        "freeze",
        "resources",
        "ledger",
    ):
        db = Store(readonly=True)
        try:
            if opts.action == "freeze":
                from .freeze import recipes

                result = recipes(db, opts.validation)
            elif opts.action == "ledger":
                from .training_report import ledger

                result = ledger(db, opts.runs)
            elif opts.action == "resources":
                from .resource_report import resources

                result = resources(db, opts.runs)
            elif opts.action == "report":
                result = summarize(db, opts.run)
            elif opts.action == "motion-compare":
                from .compare_motion import compare

                result = compare(
                    db, opts.runs, opts.methods or ["direct"] * len(opts.runs)
                )
            elif opts.action == "select":
                from planning.study_selection import select

                result = select(db, opts.runs)
            else:
                from planning.study_stats import compare_runs

                result = compare_runs(
                    db, opts.runs, opts.split, sensitivity=opts.action == "sensitivity"
                )
        finally:
            db.close()
    else:
        result = preview(opts, revision())
        if opts.action == "run" and not opts.dry_run:
            if any(x["missing"] for x in result["items"]):
                raise ValueError("required artifact missing")
            for item in result["items"]:
                item["job"] = call("submit", item["request"])
        for item in result["items"]:
            item.pop("request")
    print(json.dumps(result, allow_nan=False))
