import argparse
import json
import sys
import time
import uuid

from .contracts import Selection
from .paths import revision, run_dir
from .profiles import RECIPES, plan, recipes
from .service import call, serve
from .store import Blocked, Conflict, Store
from .supervisor import doctor
from .telemetry import tail


def submit(config_id, *, key=None, **params):
    payload = Selection(
        config_id=config_id,
        idempotency_key=key or uuid.uuid4().hex,
        **{k: v for k, v in params.items() if v is not None},
    )
    return call("submit", payload.model_dump())


def main():
    if sys.argv[1:2] == ["experiments"]:
        from .experiments import main as studies

        return studies(sys.argv[2:])
    a = argparse.ArgumentParser(prog="experiment_runtime")
    cmds = a.add_subparsers(dest="cmd", required=True)
    for k in ("doctor", "serve", "ping", "backup", "list", "profiles"):
        cmds.add_parser(k)
    for k in ("submit", "plan", "tune"):
        p = cmds.add_parser(k)
        p.add_argument("config_id", choices=list(RECIPES))
        p.add_argument("--key")
        p.add_argument("--after", nargs="+", default=[])
        p.add_argument("--dataset-id")
        p.add_argument("--checkpoint-id")
        p.add_argument("--seed", type=int)
        p.add_argument("--seconds", type=int)
    for k in (
        "status",
        "logs",
        "artifacts",
        "pause",
        "resume",
        "stop",
        "retry",
        "wait",
        "result",
    ):
        p = cmds.add_parser(k)
        p.add_argument("job_id")
        if k == "logs":
            p.add_argument("--limit", type=int, default=30)
    opts = a.parse_args()
    cmd = opts.cmd
    if cmd == "serve":
        return serve()
    if cmd == "doctor":
        result = doctor()
    elif cmd in ("ping", "backup"):
        result = call(cmd)
    elif cmd == "profiles":
        result = recipes()
    elif cmd in ("plan", "submit", "tune"):
        if cmd == "tune" and not any(
            w in opts.config_id for w in ("sweep", "pilot", "tune")
        ):
            a.error("tuning recipe required")
        payload = Selection(
            config_id=opts.config_id,
            idempotency_key=opts.key or uuid.uuid4().hex,
            depends_on=opts.after,
            dataset_id=opts.dataset_id,
            checkpoint_id=opts.checkpoint_id,
            seed=opts.seed,
            limits={"max_wall_seconds": opts.seconds} if opts.seconds else None,
        )
        result = (
            plan(payload, "cli", revision(), "preview").model_dump()
            if cmd == "plan"
            else call("submit", payload.model_dump())
        )
    elif cmd in ("pause", "resume", "stop", "retry"):
        result = call(cmd, dict(job_id=opts.job_id, idempotency_key=uuid.uuid4().hex))
    else:
        db = Store(readonly=True)
        if cmd == "list":
            result = [
                db.job(j) | dict(config_id=db.request(j).config_id) for j in db.ids()
            ]
        else:
            j = opts.job_id
            result = db.job(j)
            if cmd == "wait":
                while result["state"] in (
                    "queued",
                    "preflight",
                    "running",
                    "stopping",
                    "pausing",
                ):
                    time.sleep(1)
                    result = db.job(j)
            if cmd == "status":
                result.update(
                    request=db.request(j).model_dump(), artifacts=db.artifacts(j)
                )
            if cmd == "artifacts":
                result = db.artifacts(j)
            if cmd == "result":
                result = json.loads((run_dir(j) / "result.json").read_bytes())
            if cmd == "logs":
                result = tail(
                    run_dir(j) / "console.log",
                    limit=max(1, min(250, opts.limit)),
                    last=True,
                )
        db.close()
    print(json.dumps(result, allow_nan=False))
    if cmd == "wait" and result["state"] != "succeeded":
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, Conflict, Blocked) as e:
        print(type(e).__name__, str(e)[:240], file=sys.stderr)
        sys.exit(2)
