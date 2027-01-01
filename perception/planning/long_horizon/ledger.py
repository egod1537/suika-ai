"""Immutable, verified milestone files and a resumable checkpoint index."""

import json
import os
import platform
import shutil
from dataclasses import asdict
from tempfile import NamedTemporaryFile

import numpy as np
import psutil
import torch

from experiment_runtime.contracts import digest_obj, encode, utc
from experiment_runtime.paths import clean
from experiment_runtime.studies import CLASSIC
from perception.data.schemas import digest, write_json

from .detect import detect, gate, make_point
from .protocol import panel
from .statistics import describe, interval
from .tables import parquet


def atomic_lines(path, rows):
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf8", delete=False
    ) as out:
        for q in rows:
            out.write(encode(q) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def preserve(source, target):
    """Use separate inodes. The mutable last-safe pointer cannot alter milestones."""
    sha = digest(source)
    if target.exists():
        if target.is_symlink() or digest(target) != sha:
            raise ValueError("immutable checkpoint collision")
        return sha
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = target.parent / os.path.basename(f.name)
    try:
        shutil.copyfile(source, temp)
        if digest(temp) != sha:
            raise IOError("checkpoint copy failed")
        with temp.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return sha


def protected(rows, events):
    """Return retention set. Pruning is a separate operator action, never automatic."""
    keep = {
        r["epoch"]
        for r in rows
        if r["milestone"] or r.get("first_clear") or r.get("best")
    }
    if rows:
        keep.update([rows[0]["epoch"], rows[-1]["epoch"]])
    for q in events:
        if q["status"] in (
            "candidate",
            "confirmed",
            "needs_fresh",
            "uncertain",
            "rejected",
            "gradual",
        ):
            keep.update(q.get("baseline", {}).get("pre", []))
            keep.update(q[k] for k in ("epoch", "through", "confirmation") if k in q)
    return sorted(keep)


def memory():
    m = dict(
        rss_bytes=psutil.Process().memory_info().rss, driver_bytes=None, mps_bytes=None
    )
    if torch.backends.mps.is_available():
        m.update(
            driver_bytes=torch.mps.driver_allocated_memory(),
            mps_bytes=torch.mps.current_allocated_memory(),
        )
    return m


def statistics(games):
    d = describe(games)
    result = {
        k: d[k]
        for k in (
            "mean",
            "median",
            "p10",
            "p90",
            "first",
            "repeat",
            "top",
            "mean_drops",
            "clear_per_1000",
            "censored",
        )
    }
    result["latency_p95_ms"] = d["latency_ms"]["p95"] if d["latency_ms"] else None
    scores = np.asarray([q["score"] for q in games])
    rng = np.random.default_rng(51179)
    sample = scores[rng.integers(len(games), size=(10000, len(games)))]
    for name, values in (("mean", sample.mean(1)), ("median", np.median(sample, 1))):
        result[name + "_low"], result[name + "_high"] = interval(values)
    result["clear_low"], result["clear_high"] = d["first_ci"]
    return result


class Ledger:
    def __init__(self, c, t, study, fork):
        self.c, self.t, self.study, self.fork = c, t, study, fork
        self.design = study["design"]
        self.p = self.design["protocol"]
        self.rows = []
        self.points = []
        self.events = []
        self.cfg = study["spatial"]
        self.directory = c.path / "checkpoints"
        self.directory.mkdir(exist_ok=True)
        self.run = c.req.job_id
        self.manifest = c.path / "run_manifest.json"
        self.fixed = panel(self.p, "val")
        self.contract = digest_obj(
            dict(
                physics=digest(CLASSIC),
                spec=asdict(t.spec),
                env=study["env"],
                fixed=self.fixed,
                mode="deterministic_public",
                strategy=self.cfg,
                discount=t.cfg["gamma"],
                version=self.p["version"],
            )
        )
        self.previous_clear = False
        if self.design["begin_epoch"]:
            self.inherit_panels()
        if c.resume:
            self.meta = json.loads(self.manifest.read_bytes())
            if (
                self.meta["contract"] != self.contract
                or self.meta["job_id"] != self.run
            ):
                raise ValueError("resume ledger mismatch")
            for marker in sorted(self.directory.glob("step_*/metadata.json")):
                record = json.loads(marker.read_bytes())
                if (
                    record["epoch"] > t.epoch
                    or digest(marker.parent / "state.pt") != record["sha256"]
                ):
                    raise ValueError("milestone ahead of commit or damaged")
                self.rows.append(record)
                if record["validation"]:
                    self.read_panel(record)
            if self.rows and self.rows[-1]["epoch"] == t.epoch:
                self.events = detect(
                    self.points, self.p, schedule=self.design["checkpoints"]
                )
            elif t.epoch == self.design["begin_epoch"] and not self.rows:
                self.archive(
                    t.extra["counters"] | dict(wall_seconds=t.elapsed()),
                    t.epoch == 0 and 0 in self.design["checkpoints"],
                )
            elif (
                t.epoch in self.design["checkpoints"]
                and t.epoch > self.design["begin_epoch"]
            ):
                metrics = json.loads(t.history.read_bytes().splitlines()[-1])
                self.archive(metrics, True)
        else:
            if self.manifest.exists():
                raise ValueError("duplicate experiment identity")
            self.meta = dict(
                experiment_id=self.design["experiment_id"],
                job_id=self.run,
                git_commit=c.req.git_commit,
                dirty_flag=not clean(),
                contract=self.contract,
                config_hash=c.req.config_hash,
                env_profile=digest(CLASSIC),
                env=study["env"],
                schema=asdict(t.spec),
                strategy=self.cfg,
                reward_hash=digest_obj([study["reward"], self.cfg, study["ppo"]]),
                initialization=fork,
                action_space=t.spec.actions,
                physics_hz=t.spec.hz,
                device=t.device,
                trainer=study["ppo"],
                design=self.design,
                train_seed=c.req.seed,
                seeds=study["seeds"],
                fixed_panel=self.fixed,
                eval_mode="policy-only/deterministic",
                lookahead=0,
                seed_rule="nm-game/val, tag disjoint by panel and allocation",
                training_stream="ppo-environment",
                started=utc(),
                stop_reason=None,
                host=dict(
                    arch=platform.machine(),
                    os=platform.platform(),
                    cores=os.cpu_count(),
                    memory_bytes=psutil.virtual_memory().total,
                    python=platform.python_version(),
                    torch=str(torch.__version__),
                ),
                scheduler=dict(
                    limits=c.req.limits.model_dump(),
                    resources=c.req.resources.model_dump(),
                ),
                remaining_at_admission=getattr(c, "strategy_budget", None),
            )
            write_json(self.manifest, self.meta)

    def inherit_panels(self):
        """Cross a job boundary without hiding a pending transition or replaying any evaluation."""
        pin = self.fork["previous"]
        root = self.c.input("checkpoint").parent
        index = root / "checkpoint_index.json"
        meta = json.loads((root / "run_manifest.json").read_bytes())
        if (
            root.name != pin["job"]
            or meta["job_id"] != pin["job"]
            or digest(index) != pin["index_sha256"]
            or meta["checkpoint_index_hash"] != pin["index_sha256"]
            or meta["train_seed"] != self.c.req.seed
            or meta["stop_reason"] != "completed"
            or meta["contract"] != self.contract
        ):
            raise ValueError("inconsistent predecessor ledger")
        records = json.loads(index.read_bytes())["checkpoints"]
        if not records or records[-1]["sha256"] != pin["sha256"]:
            raise ValueError("wrong boundary checkpoint")
        self.previous_clear = any(r["first_clear"] for r in records)
        for r in records:
            if r["job_id"] != pin["job"] or not r["valid"]:
                raise ValueError("ineligible predecessor")
            if r["validation"]:
                self.read_panel(r, root)
        expected = [
            e for e in self.design["checkpoints"] if e <= self.design["begin_epoch"]
        ]
        if expected != [p.epoch for p in self.points] or not all(
            q.valid for q in self.points
        ):
            raise ValueError("missing predecessor observations")
        self.events = detect(self.points, self.p, schedule=self.design["checkpoints"])

    def read_panel(self, row, root=None):
        path = (root or self.c.path) / f"val-{row['epoch']:04d}.json"
        if row["panel_sha"] != digest(path):
            raise ValueError("validation panel content changed")
        games = json.loads(path.read_bytes())
        if [g["seed"] for g in games] != self.fixed or any(
            g["model_version"] != f"{row['job_id']}-{row['epoch']}" for g in games
        ):
            raise ValueError("wrong validation panel")
        self.points.append(
            make_point(
                self.run, row["epoch"], row["added_decisions"], games, self.contract
            )
        )
        return games

    def archive(self, m, validation):
        epoch = self.t.epoch
        counts = m
        decisions = counts["decisions"]
        first = bool(
            counts["total_removals"]
            and not self.previous_clear
            and not any(q["first_clear"] for q in self.rows)
        )
        if not validation and not first and epoch != self.design["begin_epoch"]:
            return
        if self.rows and self.rows[-1]["epoch"] == epoch:
            return
        if (
            decisions != epoch * self.p["decision_batch"]
            or self.t.step != counts["total_updates"]
        ):
            raise ValueError("checkpoint counter drift")
        dest = self.directory / f"step_{decisions:09d}"
        dest.mkdir(exist_ok=True)
        sha = preserve(self.c.path / "latest.pt", dest / "state.pt")
        pre = self.fork["pretrain"]
        record = dict(
            epoch=epoch,
            job_id=self.run,
            arm=self.design["arm"],
            train_seed=self.c.req.seed,
            checkpoint=f"{self.run}-{epoch}",
            added_decisions=decisions,
            added_drops=m["total_drops"],
            added_ticks=m["total_ticks"],
            total_decisions=decisions + pre.get("decisions", 0),
            total_drops=m["total_drops"] + pre.get("drops", 0),
            total_ticks=m["total_ticks"] + pre.get("ticks", 0),
            elapsed_s=m["wall_seconds"],
            total_wall_s=m["wall_seconds"] + pre.get("wall_s", 0),
            updates=self.t.step,
            total_updates=self.t.step + pre.get("updates", 0),
            time=utc(),
            sha256=sha,
            run_config=self.c.req.config_hash,
            git=self.c.req.git_commit,
            parent_sha=self.rows[-1]["sha256"]
            if self.rows
            else self.t.cfg.get("initial_model"),
            reward_hash=self.meta["reward_hash"],
            train_stream="ppo-environment",
            panel="VAL_FIXED" if validation else None,
            eval_seed=self.p["panel_seed"]["val"] if validation else None,
            first_clear=first,
            milestone=epoch in self.p["stage_epochs"]
            or epoch == self.design["begin_epoch"],
            validation=validation,
            valid=True,
            best=False,
            **memory(),
        )
        for key in (
            "lr",
            "entropy",
            "entropy_normalized",
            "kl",
            "clip_fraction",
            "grad_norm",
            "loss",
            "actor_loss",
            "critic_loss",
            "explained_variance",
            "target_mean",
            "target_std",
            "gae_std",
            "base_mean",
            "shaping_mean",
            "shaping_abs_p50",
            "shaping_abs_p95",
            "shaping_over_score",
            "train_reward_mean",
            "samples_s",
            "strategy_e",
            "spatial_s",
            "env_decisions_s",
            "physics_ticks_s",
        ):
            record[key] = m.get(key)
        if validation:
            record["panel_sha"] = digest(self.c.path / f"val-{epoch:04d}.json")
            games = self.read_panel(record)
            record.update(statistics(games))
            record["valid"] = self.points[-1].valid
            self.events = detect(
                self.points, self.p, schedule=self.design["checkpoints"]
            )
            record["gate"] = gate(
                self.p, self.points, [m] if epoch else [], events=self.events
            )
        write_json(dest / "metadata.json", record)
        self.rows.append(record)
        self.publish()

    def publish(self):
        rows = self.rows
        if not rows:
            return
        valid = [
            r
            for r in rows
            if r["valid"]
            and r["validation"]
            and r["latency_p95_ms"] is not None
            and r["latency_p95_ms"] < self.p["adoption"]["latency_ms"]
        ]
        best = max(valid, key=lambda r: r["median"], default=None)
        self.rows = [
            r | dict(best=bool(best and best["epoch"] == r["epoch"])) for r in rows
        ]
        index = dict(
            latest=rows[-1]["epoch"],
            best_validation=best["epoch"] if best else None,
            last_safe="resume.json",
            preserve=protected(self.rows, self.events),
            checkpoints=self.rows,
            candidates=[
                q for q in self.events if q["status"] in ("needs_fresh", "candidate")
            ],
        )
        write_json(self.c.path / "checkpoint_index.json", index)
        atomic_lines(self.c.path / "change_points.jsonl", self.events)

    def finish(self, counters, actor):
        expected = self.design["checkpoints"]
        if expected != [q.epoch for q in self.points] or not all(
            q.valid for q in self.points
        ):
            raise ValueError("unsealed checkpoints")
        self.publish()
        parquet(self.c.path / "checkpoints.parquet", self.rows)
        self.meta.update(
            ended=utc(),
            stop_reason="completed",
            elapsed=self.t.elapsed(),
            counters=counters,
            actor_sha256=actor,
            latest_epoch=self.t.epoch,
            checkpoint_index_hash=digest(self.c.path / "checkpoint_index.json"),
        )
        write_json(self.manifest, self.meta)
        for key, filename in (
            ("run-manifest", "run_manifest.json"),
            ("checkpoint-index", "checkpoint_index.json"),
            ("checkpoint-table", "checkpoints.parquet"),
            ("change-points", "change_points.jsonl"),
        ):
            self.c.output(key, filename)
