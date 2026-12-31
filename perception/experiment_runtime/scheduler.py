"""One local writer. Supervisors keep enforcing limits when this process restarts."""

import json
import os
import time

import psutil

from perception.data.schemas import digest, write_json
from perception.training.resource_guard import alive

from .contracts import ACTIVE, Selection, encode, metric, safe_id, utc
from .paths import BLOCK, PROJECT, revision, run_dir
from .profiles import RECIPES
from .store import Blocked, Conflict
from .supervisor import admission, host, launch, preflight, worker_project
from .telemetry import metrics, system
from .worker import read


def waiting_for_capacity(req, sample, active):
    """Defer only reservations that could clear when a running job finishes."""
    if not active:
        return False
    reason = admission(req, sample, active)
    if reason == "low_disk":
        # The worker never starts on this path. The next attempt still needs a
        # fresh preflight including all other reservations and the disk floor.
        return admission(req, sample) is None
    return reason in ("slots_busy", "insufficient_headroom")


class Scheduler:
    def __init__(self, store):
        self.db = store
        self.root = store.root
        self.children = {}
        self.sample = None
        self.origin = None
        self.last = 0
        self.last_roll = 0
        self.last_updates = {}
        self.last_epochs = {}

    def dispatch(self, action, payload, actor="operator"):
        j = None
        try:
            with self.db.atomic():
                if action == "submit":
                    form = Selection.model_validate(payload)
                    return self.db.submit(form, actor, revision())
                if action == "backup" and actor == "cli":
                    raise ValueError("backup outside transaction")
                if action not in ("pause", "resume", "stop", "retry"):
                    raise ValueError("unknown action")
                j = safe_id(payload["job_id"])
                if set(payload) != {"job_id", "idempotency_key"}:
                    raise ValueError("unknown control fields")
                if action in ("resume", "retry") and (
                    BLOCK.exists() or self.sample and self.sample.get("pressure") != 1
                ):
                    raise Blocked("safety_review_required")
                return self.db.control(j, action, payload["idempotency_key"], actor)
        except Exception as exc:
            self.db.audit(
                actor,
                action
                if action in ("submit", "pause", "resume", "retry", "stop")
                else "invalid",
                j,
                None,
                None,
                False,
                type(exc).__name__,
            )
            raise

    def check_dependencies(self, req):
        states = [self.db.job(k)["state"] for k in req.depends_on]
        if any(x in ("failed", "stopped", "blocked") for x in states):
            return "dependency_failed"
        if any(x != "succeeded" for x in states):
            return "waiting"
        return None

    def start(self, req, active):
        j = req.job_id
        d = run_dir(j, self.root)
        d.mkdir(mode=0o700, exist_ok=True)
        with self.db.atomic():
            self.db.transition(j, "preflight", stage="preflight")
        prev = self.db.job(j)
        project = worker_project(req)
        reason = preflight(req, active, self.sample, project=project)
        attempt = read(d / "attempt.json").get("number", 0) + 1
        if prev["checkpoint_id"]:
            a = self.db.artifact(prev["checkpoint_id"])
            if (
                a["job"] != j
                or a["kind"] != "resume"
                or not (d / "resume.json").is_file()
                or digest(d / "resume.json") != a["hash"]
            ):
                reason = "invalid_checkpoint"
        if alive(read(d / "owned.json")) or alive(read(d / "child.json")):
            reason = "existing_lease"
        write_json(
            d / "preflight.json.runtime",
            dict(at=time.time(), reason=reason, sample=self.sample),
        )
        if reason:
            with self.db.atomic():
                self.db.transition(j, "blocked", reason)
            return
        inputs = {}
        for k, aid in (("dataset", req.dataset_id), ("checkpoint", req.checkpoint_id)):
            if aid:
                inputs[k] = self.db.artifact(aid)
        if (d / "request.json").exists() and read(
            d / "request.json"
        ) != req.model_dump():
            raise Conflict("request_changed")
        write_json(d / "request.json", req.model_dump())
        write_json(d / "inputs.json", inputs)
        write_json(d / "attempt.json", dict(number=attempt, at=time.time()))
        for n in (
            "guard.json",
            "trainer.json",
            "worker.json",
            "heartbeat.json",
            "failure.json",
            "drain",
            "stop",
            "owned.json",
            "child.json",
        ):
            path = d / n
            if path.exists():
                history = d / "attempts" / str(attempt - 1)
                history.mkdir(exist_ok=True, parents=True)
                path.replace(history / n)
        log = d / "console.log"
        if log.exists() and log.stat().st_size > 2 * 1024**2:
            log.replace(d / "console.log.1")
        proc, info = launch(req, d, project=project)
        self.children[j] = proc
        with self.db.atomic():
            self.db.transition(
                j,
                "running",
                pid=info["pid"],
                started=info["created"],
                stage="starting",
                attempt=attempt,
                heartbeat=utc(),
            )

    def progress(self, j, d):
        st = self.db.job(j)
        live = read(d / "worker.json")
        heart = read(d / "heartbeat.json")
        train = read(d / "trainer.json")
        ts = max(v.get("at", 0) for v in (live, heart, train))
        if not ts or self.last_updates.get(j) == ts:
            return
        self.last_updates[j] = ts
        stage = live.get("stage", "starting")
        prog = live.get("progress", st["progress"])
        detail = live.get("metrics", {})
        if (
            train
            and train["at"] > live.get("at", 0)
            and self.db.request(j).job_type == "perception_train"
        ):
            stage = train.get("phase", stage)
            limit = self.db.request(j).limits
            steps = limit.max_steps
            prog = (
                dict(done=min(train["step"], steps), total=steps, unit="steps")
                if steps
                else dict(
                    done=min(train["epoch"], limit.max_epochs or 1),
                    total=limit.max_epochs or 1,
                    unit="epochs",
                )
            )
            detail = {
                k: train.get(k)
                for k in (
                    "epoch",
                    "step",
                    "samples_s",
                    "loss",
                    "eta",
                    "queue_depth",
                    "rss",
                    "current_allocated_memory",
                    "driver_allocated_memory",
                )
            }
        more = {
            k: heart[k]
            for k in (
                "max_rss",
                "rss_tree",
                "own_rss",
                "cpu_one_core",
                "load_1m",
                "load_5m",
                "load_15m",
                "processes",
                "swap_delta",
                "elapsed",
            )
            if k in heart
        }
        if train:
            more.update(
                {
                    k: train[k]
                    for k in ("current_allocated_memory", "driver_allocated_memory")
                    if k in train
                }
            )
        size = (
            (d / "console.log").stat().st_size if (d / "console.log").is_file() else 0
        )
        self.db.db.execute(
            "update jobs set heartbeat=?,stage=?,progress=?,cursor=? where id=?",
            (utc(), safe_id(stage), encode(prog), size, j),
        )
        self.db.event(
            j,
            "progress",
            metrics(
                more
                | detail
                | dict(
                    done=prog["done"],
                    total=prog["total"],
                    workers=self.db.request(j).resources.cpu_workers,
                )
            ),
            stage=stage,
            source="watchdog",
        )
        self.epochs(j, d)

    def epochs(self, j, d):
        p = d / "epochs.jsonl"
        if not p.is_file():
            return
        # An interrupted PPO update can leave an epoch row past the saved
        # optimizer boundary. Wait for the checkpoint receipt before publishing.
        boundary = read(d / "resume.json").get("data", {}).get("epochs_end")
        with p.open("rb") as f:
            # Offsets commit atomically with events. A controller restart cannot replay losses.
            row = self.db.db.execute(
                "select position from streams where job=? and kind='epoch'", (j,)
            ).fetchone()
            f.seek(row[0] if row else 0)
            for _ in range(30):
                line = f.readline(1048576)
                if not line.endswith(b"\n") or (
                    boundary is not None and f.tell() > boundary
                ):
                    break
                v = json.loads(line)
                detail = {**v}
                for k in ("train", "val", "metrics", "timing", "validation"):
                    if isinstance(v.get(k), dict):
                        detail.update({k + "_" + a: b for a, b in v[k].items()})
                report = v.get("detection", {})
                for k in ("f1", "precision", "recall", "id_switches", "ece"):
                    if k in report:
                        detail[k] = report[k]
                for k, info in report.get("errors", {}).items():
                    if k in (
                        "center_distance_px",
                        "radius_m",
                        "velocity_xy_m_s",
                        "tracking_velocity_xy_m_s",
                    ):
                        detail[k + "_mae"] = info["mae"]
                if "group_recall" in report:
                    detail["small_recall"] = report["group_recall"]["small"]
                self.db.event(
                    j, "metric", metrics(detail), stage="epoch", source="worker"
                )
                self.db.db.execute(
                    "insert or replace into streams values(?,?,?)",
                    (j, "epoch", f.tell()),
                )

    def finish(self, j, d, guard):
        current = self.db.job(j)
        reason = guard.get("reason", "interrupted")
        state = "failed"
        finish = read(d / "result.json")
        # The last checkpoint can land after the final worker heartbeat.
        if reason == "completed" and guard.get("exit_code") == 0:
            self.epochs(j, d)
        checkpoint = None
        p = d / "resume.json"
        if p.is_file() and read(p).get("request") == digest(d / "request.json"):
            checkpoint = self.db.add_artifact(
                j, "resume", "resume.json", digest(p), p.stat().st_size
            )
            self.db.event(j, "checkpoint", dict(artifact=metric(checkpoint, "id")))
        if guard.get("preflight"):
            state = "blocked"
        elif (
            reason == "completed"
            and guard.get("exit_code") == 0
            and finish
            and finish.get("job_id") == j
        ):
            for a in read(d / "outputs.json"):
                self.db.add_artifact(j, **a)
            state = "succeeded"
            res = finish["result"]
            self.db.event(
                j,
                "metric",
                metrics(res | dict(elapsed=finish["elapsed"])),
                stage="result",
                source="worker",
            )
            if self.db.request(j).config_id == "mps-check":
                write_json(
                    self.root / "mps.json",
                    dict(at=time.time(), lock=digest(PROJECT / "uv.lock")),
                )
        elif reason in (
            "user_stop",
            "wallclock",
            "interrupted",
            "completed",
        ) and not guard.get("killed"):
            if current["state"] == "stopping":
                state = "stopped"
            elif checkpoint and RECIPES[self.db.request(j).config_id]["resumable"]:
                state = "paused"
            elif current["state"] == "pausing":
                state, reason = "failed", "checkpoint_missing"
            else:
                state = (
                    "failed" if reason in ("interrupted", "completed") else "stopped"
                )
            if reason == "completed":
                reason = "producer_drained"
        if state == "succeeded":
            reason = None
        if state == "paused" and current["state"] == "pausing":
            reason = "pause_requested"
        self.db.transition(j, state, reason, stage=state, checkpoint=checkpoint)
        self.children.pop(j, None)

    def poll(self, j):
        d = run_dir(j, self.root)
        state = self.db.job(j)
        owned = read(d / "owned.json")
        child = self.children.get(j)
        if child:
            child.poll()
        if state["state"] == "preflight":
            if alive(owned):
                self.db.transition(
                    j,
                    "running",
                    stage="recovered",
                    pid=owned["pid"],
                    started=owned["created"],
                )
            else:
                self.db.transition(j, "blocked", "interrupted")
            return
        if state["state"] in ("pausing", "stopping"):
            (d / "stop").touch(exist_ok=True)
        self.progress(j, d)
        if (
            alive(owned)
            and owned.get("pid") == state["pid"]
            and owned.get("created") == state["start_time"]
        ):
            return
        if alive(read(d / "child.json")):
            # A lost guard is never replaced under an active worker.
            if not (d / "drain").exists():
                (d / "drain").touch()
            p = read(d / "child.json")
            try:
                proc = psutil.Process(p["pid"])
                if (
                    abs(proc.create_time() - p["created"]) < 0.01
                    and os.getpgid(proc.pid) == proc.pid
                ):
                    if time.time() - (d / "drain").stat().st_ctime > 30:
                        os.killpg(proc.pid, 9)
                    else:
                        proc.terminate()
            except (psutil.NoSuchProcess, ProcessLookupError):
                pass
            return
        self.finish(j, d, read(d / "guard.json"))

    def tick(self):
        now = time.monotonic()
        if now - self.last >= 2:
            s = host()
            if self.origin is None:
                self.origin = s.get("swap")
            with self.db.atomic():
                self.db.event(
                    None,
                    "resource",
                    system(s, self.origin),
                    stage="host",
                    source="macos",
                )
                if now - self.last_roll > 60:
                    self.db.expired(time.time())
                    self.last_roll = now
            self.sample = s
            self.last = now
        for j in self.db.ids(ACTIVE):
            with self.db.atomic():
                self.poll(j)
        active = [self.db.request(j) for j in self.db.ids(ACTIVE)]
        for j in self.db.ids(("queued",), 32):
            req = self.db.request(j)
            dep = self.check_dependencies(req)
            if dep == "waiting":
                continue
            if dep:
                with self.db.atomic():
                    self.db.transition(j, "blocked", dep)
                continue
            if waiting_for_capacity(req, self.sample, active):
                continue
            try:
                self.start(req, active)
            except Exception as exc:
                if self.db.job(j)["state"] == "preflight" and not alive(
                    read(run_dir(j, self.root) / "owned.json")
                ):
                    with self.db.atomic():
                        self.db.transition(j, "blocked", "preflight_failure")
                print("launch error", j, type(exc).__name__, flush=True)
            break
