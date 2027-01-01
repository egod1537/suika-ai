"""Derive locked recipes only from a sealed validation cohort and a registered actor."""

import json
import re
from copy import deepcopy

from perception.data.schemas import digest

from .contracts import digest_obj
from .paths import confined, run_dir

SCHEDULES = {
    "test_locked": (100, 360, 1800, 100000, 180),
    "stress": (3, 1650, 400000, 20000000, 480),
}


def schedule(split):
    games, seconds, decisions, ticks, episode = SCHEDULES[split]
    return (
        games,
        seconds,
        dict(
            decision_limit_eval=decisions,
            tick_limit_eval=ticks,
            max_time_per_episode_s=episode,
            eval_budget=games * decisions,
        ),
    )


def check_lock(study):
    e, env = study["experiment"], study["env"]
    if e["split"] == "val":
        if "lock" in e:
            raise ValueError("validation must be separate")
        return
    if e["split"] not in SCHEDULES or "lock" not in e:
        raise ValueError("unverified evaluation partition")
    pin = e["lock"]
    games, seconds, limits = schedule(e["split"])
    keys = {
        "actor",
        "actor_sha",
        "training",
        "training_seed",
        "validation",
        "scores_sha",
        "manifest_sha",
        "seeds_sha",
    }
    if (
        set(pin) != keys
        or e["workers"] != 1
        or e["n"] != games
        or e["seconds"] != seconds
        or any(env[k] != v for k, v in limits.items())
        or pin["training_seed"] != study["seeds"]["train"][0]
        or not re.fullmatch("a[a-f0-9]{24}", pin["actor"])
        or any(
            not re.fullmatch("j[a-f0-9]{16}", pin[k])
            for k in ("validation", "training")
        )
        or any(
            not re.fullmatch("[a-f0-9]{64}", pin[k])
            for k in ("actor_sha", "scores_sha", "manifest_sha", "seeds_sha")
        )
        or pin["seeds_sha"] != digest_obj(study["seeds"])
        or study["model"]["observation"] != "oracle"
        or study["model"]["feature_set"] in ("F2", "F3")
    ):
        raise ValueError("invalid frozen cohort, actor, or budget")


def single(db, job, kind):
    if db.job(job)["state"] != "succeeded":
        raise ValueError("run was not successful")
    found = [a for a in db.artifacts(job) if a["kind"] == kind]
    if len(found) != 1:
        raise ValueError("expected one registered artifact")
    meta = db.artifact(found[0]["id"])
    path = confined(run_dir(job, db.root), meta["path"])
    if meta["job"] != job or meta["kind"] != kind or digest(path) != meta["hash"]:
        raise ValueError("modified artifact")
    return meta, path


def evidence(db, job):
    from planning.state import seed_for

    from .studies import CLASSIC, fingerprint

    manifest, path = single(db, job, "manifest")
    data = json.loads(path.read_bytes())
    scores, path = single(db, job, "scores")
    rows = json.loads(path.read_bytes())
    study = data["resolved"]
    e = study["experiment"]
    inp = data["inputs"]["checkpoint"]
    actor, _ = single(db, inp["job"], "actor")
    parent = db.request(inp["job"])
    q = db.request(job)
    games, seconds, limits = schedule("test_locked")
    if (
        e["kind"] != "actor"
        or e["split"] != "val"
        or e["n"] != games
        or study["model"]["observation"] != "oracle"
        or study["model"]["feature_set"] in ("F2", "F3")
        or q.checkpoint_id != actor["id"]
        or q.job_type != "rl_eval"
        or q.seed != study["seeds"]["val"]
        or q.limits.max_wall_seconds != seconds
        or q.limits.max_episodes != games
        or parent.job_type != "rl_train"
        or parent.seed != study["seeds"]["train"][0]
        or data["fingerprint"] != fingerprint(q)
        or data["environment_sha256"] != digest(CLASSIC)
        or any(actor[k] != inp[k] for k in ("kind", "id", "job", "hash"))
        or any(study["env"][k] != v for k, v in limits.items())
        or len(rows) != games
    ):
        raise ValueError("need a full matched primary validation run")
    for i, r in enumerate(rows):
        if (
            r["split"] != "val"
            or r["episode"] != i
            or r["model_version"] != actor["id"]
            or r["illegal"] != 0
            or r["seed"] != seed_for("nm-game", "val", study["seeds"]["val"], i)
            or r["termination_reason"]
            not in ("gameover", "drop_limit", "decision_limit", "tick_limit")
            or not 0
            < r["drops"]
            <= r["decisions"]
            <= study["env"]["decision_limit_eval"]
            or r["decisions"] != len(r["actions"])
            or len(r["durations"]) != r["decisions"]
            or sum(r["durations"]) != r["ticks"]
        ):
            raise ValueError("incomplete or mismatched validation evidence")
    pin = dict(
        actor=actor["id"],
        actor_sha=actor["hash"],
        training=actor["job"],
        training_seed=parent.seed,
        validation=job,
        scores_sha=scores["hash"],
        manifest_sha=manifest["hash"],
        seeds_sha=digest_obj(study["seeds"]),
    )
    return pin, study


def recipes(db, job):
    """Print minimal JSON for code review. This function cannot register or run a trial."""
    pin, study = evidence(db, job)
    blocks = {}
    for split in SCHEDULES:
        n, seconds, limits = schedule(split)
        changes = deepcopy(study["experiment"]["changes"])
        changes.update({"env." + k: v for k, v in limits.items()})
        blocks[split] = dict(
            kind="actor",
            split=split,
            workers=1,
            n=n,
            seconds=seconds,
            changes=changes,
            lock=pin,
        )
    return blocks


def verify(c):
    from contextlib import closing

    from .store import Store

    study = c.options["study"]
    check_lock(study)
    e = study["experiment"]
    pin = e["lock"]
    with closing(Store(readonly=True)) as db:
        expected, original = evidence(db, pin["validation"])
    _, seconds, limits = schedule(e["split"])
    if (
        expected != pin
        or c.req.checkpoint_id != pin["actor"]
        or digest(c.input("checkpoint")) != pin["actor_sha"]
        or c.req.limits.max_wall_seconds != seconds
        or c.req.limits.max_episodes != e["n"]
        or c.req.seed != study["seeds"][e["split"]]
        # Earlier matched validation manifests predate the optional critic
        # residual. They always used the original pooled value layer.
        or ({"value_context": "pooled"} | original["model"]) != study["model"]
        or original["env"] | limits != study["env"]
        or original["selection"] != study["selection"]
    ):
        raise ValueError("selection or public inputs changed after validation")
