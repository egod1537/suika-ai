"""Single writer SQLite ledger. Readers use a read-only WAL connection."""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from .contracts import (
    ACTIVE,
    MOVES,
    Event,
    Request,
    Status,
    digest_obj,
    encode,
    metric,
    safe_id,
    utc,
)
from .paths import ROOT, confined, run_dir
from .profiles import RECIPES, input_kinds, plan
from .studies import fingerprint

DDL = """
CREATE TABLE IF NOT EXISTS requests(
 id TEXT PRIMARY KEY, ikey TEXT UNIQUE NOT NULL, input_hash TEXT NOT NULL,
 body TEXT NOT NULL, created REAL NOT NULL);
CREATE TRIGGER IF NOT EXISTS immutable BEFORE UPDATE ON requests BEGIN SELECT RAISE(ABORT,'immutable request'); END;
CREATE TRIGGER IF NOT EXISTS permanent BEFORE DELETE ON requests BEGIN SELECT RAISE(ABORT,'immutable request'); END;
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY REFERENCES requests(id),state TEXT,stage TEXT,reason TEXT,
 pid INTEGER,started REAL, heartbeat TEXT, seq INTEGER DEFAULT 0,
 progress TEXT, checkpoint TEXT, cursor INTEGER DEFAULT 0, updated REAL, attempt INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS states ON jobs(state,updated);
CREATE TABLE IF NOT EXISTS events(
 seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, job TEXT, kind TEXT, body TEXT);
CREATE INDEX IF NOT EXISTS history ON events(job,at);
CREATE INDEX IF NOT EXISTS timeline ON events(at,kind);
CREATE TABLE IF NOT EXISTS audit(
 seq INTEGER PRIMARY KEY, at TEXT, actor TEXT, action TEXT, job TEXT, old_state TEXT,new_state TEXT,ok INTEGER,reason TEXT);
CREATE TABLE IF NOT EXISTS artifacts(
 id TEXT PRIMARY KEY,job TEXT REFERENCES requests(id),kind TEXT,path TEXT,hash TEXT,bytes INTEGER,shared INTEGER,
 UNIQUE(job,path,hash));
CREATE INDEX IF NOT EXISTS belongs ON artifacts(job);
CREATE TABLE IF NOT EXISTS commands(ikey TEXT PRIMARY KEY,payload TEXT,result TEXT);
CREATE TABLE IF NOT EXISTS streams(job TEXT,kind TEXT,position INTEGER,PRIMARY KEY(job,kind));
CREATE TABLE IF NOT EXISTS rollup(minute INTEGER, job TEXT, name TEXT, n INTEGER, sum REAL, lo REAL, hi REAL,unit TEXT,
 PRIMARY KEY(minute,job,name));
PRAGMA user_version=1;
"""


class Conflict(Exception):
    pass


class Blocked(Exception):
    pass


class Store:
    def __init__(self, root=ROOT, *, readonly=False):
        self.root = root
        fn = root / "jobs.sqlite3"
        if fn.is_symlink():
            raise ValueError("database symlink")
        self.db = sqlite3.connect(
            fn.as_uri() + "?mode=ro" if readonly else fn,
            uri=readonly,
            timeout=2,
            isolation_level=None,
        )
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma foreign_keys=on")
        if self.db.execute("pragma user_version").fetchone()[0] > 1:
            raise RuntimeError("unsupported ledger version")
        if not readonly:
            self.db.execute("pragma journal_mode=WAL")
            self.db.execute("pragma synchronous=FULL")
            self.db.executescript(DDL)

    def close(self):
        self.db.close()

    def backup(self):
        path = self.root / "backups" / f"runtime-{time.time_ns()}.sqlite3"
        dest = sqlite3.connect(path)
        try:
            self.db.backup(dest)
        finally:
            dest.close()
        return path.name

    @contextmanager
    def atomic(self):
        self.db.execute("begin immediate")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def request(self, j):
        row = self.db.execute(
            "select body from requests where id=?", (safe_id(j),)
        ).fetchone()
        if not row:
            raise KeyError("unknown job")
        return Request.model_validate_json(row[0])

    def job(self, j):
        r = self.db.execute("select * from jobs where id=?", (safe_id(j),)).fetchone()
        if not r:
            raise KeyError("unknown job")
        return Status(
            job_id=j,
            state=r["state"],
            stage=r["stage"],
            progress=json.loads(r["progress"]),
            metrics_seq=r["seq"],
            pid=r["pid"],
            start_time=r["started"],
            last_heartbeat_utc=r["heartbeat"],
            reason_code=r["reason"],
            checkpoint_id=r["checkpoint"],
            log_cursor=r["cursor"],
        ).model_dump()

    def ids(self, states=(), limit=50, offset=0):
        cond = (
            " WHERE jobs.state in (" + ",".join("?" for _ in states) + ")"
            if states
            else ""
        )
        sql = (
            "select jobs.id from jobs join requests r on r.id=jobs.id"
            + cond
            + " order by r.rowid "
            + ("asc" if states == ("queued",) else "desc")
            + " limit ? offset ?"
        )
        return [r[0] for r in self.db.execute(sql, (*states, limit, offset))]

    def audit(self, actor, action, j, old, new, ok=True, reason=None):
        self.db.execute(
            "insert into audit(at,actor,action,job,old_state,new_state,ok,reason) values(?,?,?,?,?,?,?,?)",
            (utc(), actor, action, j, old, new, int(ok), reason),
        )

    def event(self, j, kind, metrics, stage="runtime", source="scheduler"):
        cur = self.db.execute(
            "insert into events(at,job,kind) values (?,?,?)", (time.time(), j, kind)
        )
        seq = cur.lastrowid
        obj = Event(
            event_id=seq,
            timestamp_utc=utc(),
            monotonic_ns=time.monotonic_ns(),
            job_id=j,
            run_id=j,
            source=source,
            stage=stage,
            kind=kind,
            metrics=metrics,
        )
        self.db.execute(
            "update events set body=? where seq=?", (obj.model_dump_json(), seq)
        )
        if j:
            self.db.execute(
                "update jobs set seq=?,updated=? where id=?", (seq, time.time(), j)
            )
        return seq

    def events(self, after=0, limit=100, *, job=None):
        sql = (
            "select body from events where seq>?"
            + (" and job=?" if job else "")
            + " order by seq limit ?"
        )
        args = (after, job, limit) if job else (after, limit)
        return [json.loads(r[0]) for r in self.db.execute(sql, args)]

    def transition(self, j, state, reason=None, actor="scheduler", **attrs):
        old = self.job(j)["state"]
        if state not in MOVES[old]:
            raise Conflict("illegal state transition")
        if not attrs.keys() <= {
            "pid",
            "started",
            "stage",
            "progress",
            "checkpoint",
            "cursor",
            "heartbeat",
            "attempt",
        }:
            raise ValueError("fields")
        attrs.update(state=state, reason=reason, updated=time.time())
        if state not in ACTIVE:
            attrs.update(pid=None, started=None)
        self.db.execute(
            "update jobs set " + ",".join(k + "=?" for k in attrs) + " where id=?",
            (*attrs.values(), j),
        )
        self.event(
            j,
            "transition",
            dict(
                state=metric(state, "state"),
                previous_state=metric(old, "state"),
                reason=metric(reason, "code"),
            ),
            stage=state,
        )
        self.audit(actor, "transition", j, old, state, True, reason)

    def submit(self, form, actor, sha):
        h = digest_obj([form.model_dump(), actor])
        r = self.db.execute(
            "select id,input_hash from requests where ikey=?", (form.idempotency_key,)
        ).fetchone()
        if r:
            if h != r[1]:
                raise Conflict("idempotency key in use")
            return self.job(r[0])
        if len(self.ids(("queued",), 32)) >= 32:
            raise Blocked("queue_full")
        for dep in form.depends_on:
            self.request(dep)
        recipe = RECIPES.get(form.config_id)
        if not recipe:
            raise ValueError("unknown config")
        dh = None
        dataset_job = None
        for aid, typ in (
            (form.dataset_id, "dataset"),
            (form.checkpoint_id, "checkpoint"),
        ):
            if aid:
                a = self.artifact(aid)
                if (
                    a["kind"] != input_kinds(recipe).get(typ)
                    or self.job(a["job"])["state"] != "succeeded"
                ):
                    raise Conflict("incompatible artifact")
                if typ == "dataset":
                    dh = a["hash"]
                    dataset_job = a["job"]
                elif recipe["requires"] == "study-film" and dataset_job != a["job"]:
                    raise Conflict("actor and scores must have the same producer")
        j = "j" + uuid.uuid4().hex[:16]
        req = plan(form, actor, sha, j, dh)
        if "study" in recipe["options"]:
            identity = fingerprint(req)
            for row in self.db.execute(
                "select body from requests join jobs using(id) where jobs.state not in ('failed','stopped') and json_extract(body,'$.config_hash')=?",
                (req.config_hash,),
            ):
                prior = Request.model_validate_json(row[0])
                if fingerprint(prior) == identity:
                    raise Conflict(f"existing run {prior.job_id}")
        self.db.execute(
            "insert into requests values(?,?,?,?,?)",
            (j, req.idempotency_key, h, req.model_dump_json(), time.time()),
        )
        self.db.execute(
            "insert into jobs(id,state,stage,updated,progress) values(?,?,?,?,?)",
            (
                j,
                "queued",
                "waiting",
                time.time(),
                encode(dict(done=0, total=1, unit="job")),
            ),
        )
        self.event(j, "transition", dict(state=metric("queued", "state")))
        self.audit(actor, "submit", j, None, "queued")
        return self.job(j)

    def control(self, j, action, key, actor):
        safe_id(key)
        payload = encode([j, action, actor])
        existing = self.db.execute(
            "select payload,result from commands where ikey=?", (key,)
        ).fetchone()
        if existing:
            if existing[0] != payload:
                raise Conflict("idempotency key in use")
            return self.job(j)
        current = self.job(j)
        old = current["state"]
        cfg = RECIPES[self.request(j).config_id]
        if action == "pause" and old == "running" and cfg["resumable"]:
            state = "pausing"
        elif (
            action == "stop"
            and old in (*ACTIVE, "queued", "paused", "blocked")
            and old != "stopping"
        ):
            state = "stopping" if old in ACTIVE else "stopped"
        elif action == "resume" and old == "paused" and current["checkpoint_id"]:
            state = "queued"
        elif action == "retry" and old in ("stopped", "failed", "blocked"):
            if current["reason_code"] in (
                "oom",
                "invalid_loss",
                "memory_budget",
                "critical_pressure",
                "warning_pressure",
                "telemetry_failure",
                "swap_growth",
                "crash",
                "stall",
            ):
                raise Blocked("safety_review_required")
            if old == "failed" and not current["checkpoint_id"]:
                raise Conflict("no recovery checkpoint")
            state = "queued"
        else:
            raise Conflict("control unavailable")
        if state == "queued" and len(self.ids(("queued",), 32)) >= 32:
            raise Blocked("queue_full")
        self.transition(j, state, actor=actor, stage=state)
        self.audit(actor, action, j, old, state)
        ans = self.job(j)
        self.db.execute(
            "insert into commands values(?,?,?)", (key, payload, encode(ans))
        )
        return ans

    def add_artifact(self, j, kind, path, sha, size, shared=False):
        p = confined(run_dir(j, self.root), path)
        if not p.is_file() or p.stat().st_size != size:
            raise ValueError("artifact unavailable")
        aid = "a" + digest_obj([j, path, sha])[:24]
        self.db.execute(
            "insert or ignore into artifacts values(?,?,?,?,?,?,?)",
            (aid, j, kind, path, sha, size, int(shared)),
        )
        return aid

    def artifact(self, aid):
        r = self.db.execute(
            "select * from artifacts where id=?", (safe_id(aid),)
        ).fetchone()
        if not r:
            raise KeyError("unknown artifact")
        return dict(r)

    def artifacts(self, j):
        return [
            dict(r)
            for r in self.db.execute(
                "select id,job,kind,hash,bytes,shared from artifacts where job=? order by rowid desc limit 80",
                (j,),
            )
        ]

    def expired(self, now):
        # Only our own high-frequency telemetry. Never delete transitions, checkpoints or audit.
        rows = self.db.execute(
            "select seq,at,job,body from events where at<? and kind in ('resource','heartbeat','progress') order by at limit 600",
            (now - 86400,),
        ).fetchall()
        for r in rows:
            for k, m in json.loads(r["body"])["metrics"].items():
                v = m["value"]
                if type(v) in (int, float):
                    self.db.execute(
                        "insert into rollup values(?,?,?,1,?,?,?,?) on conflict(minute,job,name) do update set n=n+1,sum=sum+excluded.sum,lo=min(lo,excluded.lo),hi=max(hi,excluded.hi)",
                        (int(r["at"] // 60), r["job"] or "", k, v, v, v, m["unit"]),
                    )
        self.db.executemany(
            "delete from events where seq=?", [(r["seq"],) for r in rows]
        )
        self.db.execute(
            "delete from rollup where minute<?", (int((now - 30 * 86400) // 60),)
        )
