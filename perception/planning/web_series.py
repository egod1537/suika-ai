"""Join five disjoint, scheduler-limited browser batches into one paired report."""

from experiment_runtime.profiles import RECIPES
from experiment_runtime.store import Store

from .comparison import verified
from .state import seed_for


def check(rows, gt, offset, suite, base):
    if len(rows) != 20 or len(gt) != 20 or offset not in range(0, 100, 20):
        raise ValueError("expected a block of twenty games")
    for i, (rgb, reference) in enumerate(zip(rows, gt, strict=True)):
        seed = seed_for("game", suite, base, offset + i)
        if any(r["seed"] != seed or r["episode"] != i for r in (rgb, reference)):
            raise ValueError("unpaired browser batch")
        rgb["episode"] = reference["episode"] = offset + i


def combine(c):
    from .web_closed import publish

    parts = {}
    warmup = []
    suite = c.options["suite"]
    device = c.options["device"]
    if len(c.req.depends_on) != 5 or c.req.limits.max_episodes != 100:
        raise ValueError("five parts required")
    db = Store(readonly=True)
    try:
        for j in c.req.depends_on:
            req = db.request(j)
            opt = RECIPES[req.config_id]["options"]
            offset = opt.get("offset", 0)
            if (
                req.job_type != "policy_closed_loop_eval"
                or req.profile_id != "classic512"
                or opt.get("aggregate")
                or opt.get("suite") != suite
                or opt.get("device") != device
                or req.checkpoint_id != c.req.checkpoint_id
                or req.git_commit != c.req.git_commit
                or req.seed != c.req.seed
                or offset in parts
                or req.limits.max_episodes != 20
            ):
                raise ValueError("incompatible browser batches")
            data, _ = verified(db, j, "web-batch")
            check(data["rgb"], data["gt"], offset, suite, c.req.seed)
            if not data["isolation"].get("unavailable"):
                raise ValueError("missing process isolation report")
            parts[offset] = data
            warmup.extend(data["warmup"])
            c.progress("joining", len(parts), 5, "batches")
    finally:
        db.close()
    rows = [row for k in sorted(parts) for row in parts[k]["rgb"]]
    refs = [row for k in sorted(parts) for row in parts[k]["gt"]]
    isolation = [parts[k]["isolation"] for k in sorted(parts)]
    return publish(
        c, rows, refs, c.input("checkpoint"), device, suite, warmup, isolation
    )
