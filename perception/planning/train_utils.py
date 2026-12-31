import math
import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch

from experiment_runtime.contracts import digest_obj, encode
from experiment_runtime.paths import PROJECT
from perception.data.schemas import digest, write_json
from perception.training import checkpoint as checkpoint
from perception.training.progress import Progress

from .policy import Actor, ActorCritic, load_actor


def initialize(seed, device):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if device == "mps":
        if (
            not torch.backends.mps.is_available()
            or os.getenv("PERCEPTION_WATCHED") != "1"
        ):
            raise RuntimeError("native supervision required")
        torch.mps.set_per_process_memory_fraction(0.4)
    elif device != "cpu":
        raise ValueError("device")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Training:
    def __init__(self, c, cfg, spec, algorithm, data_hash=None):
        self.c = c
        self.cfg = cfg
        self.device = cfg["device"]
        self.p = Progress(c.path, self.device)
        self.spec = spec
        self.algorithm = algorithm
        self.identity = dict(
            git=c.req.git_commit,
            configuration=c.req.config_hash,
            arguments=digest_obj(cfg),
            data_hash=data_hash,
            seed=c.req.seed,
            algorithm=algorithm,
            lock=digest(PROJECT / "uv.lock"),
            spec=asdict(spec),
        )
        if "teacher_samples" in cfg:
            self.identity.update(
                teacher_samples=cfg["teacher_samples"],
                teacher_config=cfg["teacher_config"],
            )
        self.model = ActorCritic(spec).to(self.device)
        self.params = sum(a.numel() for a in self.model.parameters())
        self.history = c.path / "epochs.jsonl"
        self.started = time.perf_counter()
        self.previous = 0.0
        self.step = 0
        self.epoch = 0
        self.best = -math.inf
        self.extra = {}
        self.last_beat = 0

    def optimizer(self, updates):
        cfg = self.cfg
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg.get("weight_decay", 1e-4),
        )
        warm = max(1, min(50, updates // 20))

        def schedule(i):
            if i < warm:
                return (i + 1) / warm
            return 0.1 + 0.9 * 0.5 * (
                1 + math.cos(math.pi * min(1, (i - warm) / max(1, updates - warm)))
            )

        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.opt, schedule)

    def elapsed(self):
        return self.previous + time.perf_counter() - self.started

    def save(self, extra, *, best=False):
        state = dict(
            identity=self.identity,
            model=self.model.state_dict(),
            optimizer=self.opt.state_dict(),
            scheduler=self.schedule.state_dict(),
            rng=checkpoint.rng_state(self.device),
            step=self.step,
            epoch=self.epoch,
            best=self.best,
            seconds=self.elapsed(),
            extra=extra,
            arguments=self.cfg,
        )
        checkpoint.save(self.c.path / "latest.pt", state)
        if best:
            checkpoint.save(self.c.path / "best.pt", state)
        receipt = dict(
            step=self.step, epoch=self.epoch, sha=digest(self.c.path / "latest.pt")
        )
        if "journal" in extra:
            receipt["epochs_end"] = extra["journal"]["epochs.jsonl"]["end"]
        self.c.checkpoint(self.algorithm, receipt)

    def resume(self):
        latest = self.c.path / "latest.pt"
        if not self.c.resume:
            return False
        if digest(latest) != self.c.resume["data"]["sha"]:
            raise ValueError("bad training checkpoint")
        s = checkpoint.load_run(latest)
        if s["identity"] != self.identity:
            raise ValueError("changed learning identity")
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["optimizer"])
        self.schedule.load_state_dict(s["scheduler"])
        self.step, self.epoch, self.best, self.previous, self.extra = (
            s["step"],
            s["epoch"],
            s["best"],
            s["seconds"],
            s["extra"],
        )
        checkpoint.restore_rng(s["rng"])
        return True

    def log(self, m):
        with self.history.open("a") as f:
            f.write(encode(m) + "\n")
            f.flush()
        print(
            encode(
                {
                    k: v
                    for k, v in m.items()
                    if k
                    in (
                        "epoch",
                        "step",
                        "score_mean",
                        "decisions",
                        "loss",
                        "kl",
                        "val_score",
                        "samples_s",
                    )
                }
            ),
            flush=True,
        )

    def beat(self, stage, done, total, unit="decisions", *, force=False, **metrics):
        now = time.perf_counter()
        if not force and now - self.last_beat < 2:
            return
        self.last_beat = now
        self.p.send(
            force=True, phase=stage, step=self.step, epoch=self.epoch, **metrics
        )
        self.c.progress(stage, int(done), int(total), unit, force=True, **metrics)

    def export(self, use_best=True):
        path = self.c.path / ("best.pt" if use_best else "latest.pt")
        s = checkpoint.load_run(path)
        model = ActorCritic(self.spec)
        model.load_state_dict(s["model"])
        actor = Actor(self.spec)
        weights = {
            k: v
            for k, v in s["model"].items()
            if not k.startswith(("critic.", "auxiliary."))
        }
        actor.load_state_dict(weights)
        meta = dict(
            identity=self.identity,
            spec=asdict(self.spec),
            normalization=dict(
                reward_scale=self.cfg.get("reward_scale", 1.0),
                value_mean=self.cfg.get("value_mean", 0.0),
                coordinates="board normalized",
                velocity_reference=self.spec.velocity_reference,
                unobserved=["danger", "cooldown"],
            ),
            version=s["epoch"],
            step=s["step"],
            policy_id=f"{self.c.req.job_id}-{s['epoch']}",
        )
        # Reuse transactional save verification. Export contains only the actor state.
        a = self.c.path / "actor.weights.pt"
        checkpoint.save(a, dict(format="actor-only-v1", model=weights, **meta))
        sha = digest(a)
        restored = load_actor(a, sha)
        for k, v in restored.state_dict().items():
            if not torch.equal(v, weights[k]):
                raise ValueError("actor roundtrip")
        full = self.c.path / "policy.weights.pt"
        checkpoint.save(full, dict(format="policy-value-v1", model=s["model"], **meta))
        write_json(
            self.c.path / "export.json",
            dict(
                **meta,
                actor_sha256=sha,
                training_sha256=digest(full),
                actor_parameters=sum(v.numel() for v in actor.parameters()),
                critic_in_actor=False,
                search_calls=0,
            ),
        )
        self.c.output("actor", "actor.weights.pt")
        self.c.output("search-model", "policy.weights.pt")
        self.c.output("export", "export.json")
        return sha
