"""All queries are bounded and read-only. Heavy files stay private."""

import hashlib
import json
import os
import re
import stat
import time
from contextlib import contextmanager

from experiment_runtime.contracts import ACTIVE
from experiment_runtime.paths import confined, run_dir
from experiment_runtime.profiles import RECIPES
from experiment_runtime.store import Store

SHARED = {
    "scores": "application/json",
    "labels": "application/json",
    "board": "image/png",
    "comparison": "image/png",
    "vision-report": "application/json",
    "profile": "application/json",
    "profile-csv": "text/csv",
    "evaluation": "application/json",
    "comparison-table": "application/json",
}
MAX_RESPONSE = 2 * 1024**2


def bounded_read(path, limit=MAX_RESPONSE):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > limit:
            raise PermissionError("file not shareable")
        v = f.read(limit + 1)
    if len(v) > limit:
        raise PermissionError("file too large")
    return v


def verified_file(store, aid):
    a = store.artifact(aid)
    if not a["shared"] or a["kind"] not in SHARED:
        raise PermissionError("private artifact")
    p = confined(run_dir(a["job"], store.root), a["path"])
    value = bounded_read(p)
    if len(value) != a["bytes"] or hashlib.sha256(value).hexdigest() != a["hash"]:
        raise PermissionError("changed artifact")
    return value, SHARED[a["kind"]]


def validated(d, name, max_size=MAX_RESPONSE):
    file = confined(d, name)
    return json.loads(bounded_read(file, max_size)) if file.exists() else None


def last_event(db, kind, j=None):
    q = "select at,body from events where kind=? and job is ? order by seq desc limit 1"
    row = db.db.execute(q, (kind, j)).fetchone()
    return (row[0], json.loads(row[1])) if row else (None, None)


def job_summary(db, j, detail=False):
    r = db.request(j)
    st = db.job(j)
    d = run_dir(j, db.root)
    meta = {
        k: v
        for k, v in r.model_dump().items()
        if k not in ("requested_by", "idempotency_key")
    }
    out = dict(
        **st,
        request=meta,
        resumable=RECIPES.get(r.config_id, {}).get("resumable", False),
    )
    if st["state"] == "succeeded":
        a = db.db.execute(
            "select * from artifacts where job=? and kind='result' order by rowid desc limit 1",
            (j,),
        ).fetchone()
        if a and a["bytes"] <= MAX_RESPONSE:
            value = bounded_read(confined(d, a["path"]))
            if hashlib.sha256(value).hexdigest() == a["hash"]:
                body = json.loads(value)
                # Never serve a raw result, privileged path, untrusted log or arbitrary field.
                out["result"] = {
                    k: v
                    for k, v in body["result"].items()
                    if type(v) in (float, int, bool)
                    or (
                        k
                        in (
                            "agent",
                            "suite",
                            "device",
                            "algorithm",
                            "observation",
                            "action_mode",
                            "split",
                            "mask",
                            "distortion",
                            "decision",
                            "selection",
                            "winner",
                            "promotion_reason",
                        )
                        and isinstance(v, str)
                        and re.fullmatch("[a-zA-Z0-9_. -]{1,80}", v)
                    )
                }
                out["elapsed"] = body["elapsed"]
    if detail:
        out["artifacts"] = db.artifacts(j)
        out["latest"] = last_event(db, "progress", j)[1]
        out["guard"] = validated(d, "guard.json", 4096)
        out["preflight"] = validated(d, "preflight.json.runtime", 8192)
        out["attempts"] = db.db.execute(
            "select attempt from jobs where id=?", (j,)
        ).fetchone()[0]
        out["transitions"] = [
            json.loads(r[0])
            for r in db.db.execute(
                "select body from events where job=? and kind='transition' order by seq desc limit 40",
                (j,),
            )
        ]
    return out


def overview(db):
    at, system = last_event(db, "resource")
    rows = db.db.execute("select state,count(*) from jobs group by state")
    active = [job_summary(db, j, True) for j in db.ids(ACTIVE, 4)]
    warnings = [
        json.loads(r[0])
        for r in db.db.execute(
            """select body from events where kind='transition' and json_extract(body,'$.metrics.state.value')
  in ('failed','blocked','paused') order by seq desc limit 8"""
        )
    ]
    return dict(
        resources=system,
        stale=at is None or time.time() - at > 10,
        age_seconds=time.time() - at if at else None,
        counts=dict(rows),
        active=active,
        warnings=warnings,
        queue=[job_summary(db, j) for j in db.ids(("queued",), 8)],
        seq=db.db.execute("select coalesce(max(seq),0) from events").fetchone()[0],
        db_bytes=sum(
            p.stat().st_size
            for p in db.root.glob("jobs.sqlite3*")
            if p.is_file() and not p.is_symlink()
        ),
        recent=[job_summary(db, j) for j in db.ids(limit=8)],
    )


def history(db, j, names, start, end, resolution, limit=600, kind=None):
    if j != "host":
        db.request(j)
    if end < start or end - start > 31 * 86400:
        raise ValueError("invalid time range")
    query = "select body,at from events where job is ? and at between ? and ?"
    args = [None if j == "host" else j, start, end]
    if kind:
        query += " and kind=?"
        args.append(kind)
    else:
        query += " and kind in ('resource','progress','metric')"
    rows = db.db.execute(query + " order by seq desc limit 5000", args)
    selected = []
    buckets = set()
    for s, at in rows:
        bucket = int(at / resolution) if resolution else None
        if resolution and bucket in buckets:
            continue
        obj = json.loads(s)
        if names:
            obj["metrics"] = {k: v for k, v in obj["metrics"].items() if k in names}
            if not obj["metrics"]:
                continue
        selected.append(obj)
        buckets.add(bucket)
        if len(selected) >= limit:
            break
    rolls = []
    if start < time.time() - 86400:
        q = db.db.execute(
            "select * from rollup where job=? and minute between ? and ? order by minute desc limit 1500",
            ("" if j == "host" else j, int(start / 60), int(end / 60)),
        )
        rolls = [dict(r) for r in q if not names or r["name"] in names][:limit]
    return dict(
        events=selected[::-1], rollups=rolls[::-1], bounded=len(selected) == limit
    )


def roots(db, j, episode, step):
    req = db.request(j)
    if req.job_type not in (
        "mcts_benchmark",
        "mcts_rollout",
        "expert_iteration",
        "policy_eval",
    ):
        raise KeyError("no roots")
    d = run_dir(j, db.root)
    if step is None:
        latest = validated(d, "live.json", 131072)
        if latest and episode == 0 and not (d / "roots-0.json").exists():
            return dict(
                root=latest,
                live=db.job(j)["state"] == "running",
                available=latest["step"] + 1,
            )
    path = f"roots-{episode}.json"
    arr = validated(d, path, 8 * 1024**2)
    if not arr:
        return dict(root=None, live=False, available=0)
    if not isinstance(arr, list) or len(arr) > 512:
        raise PermissionError("bad replay")
    n = len(arr) - 1 if step is None else step
    if n >= len(arr):
        raise KeyError("decision not found")
    row = arr[n]
    if row.get("step") != n:
        raise ValueError("tick/decision mismatch")
    return dict(root=row, live=False, available=len(arr))


@contextmanager
def reader(root):
    db = Store(root, readonly=True)
    try:
        yield db
    finally:
        db.close()
