"""Private rollout provenance. Only sealed validation rows are eligible for comparison."""

import json
import shutil

import numpy as np

from experiment_runtime.contracts import encode
from perception.data.schemas import write_json

from .study_journal import RolloutJournal


class StudyLog:
    def __init__(self, c, trainer, study):
        self.c = c
        self.t = trainer
        self.study = study
        self.events = c.path / "training-cycles.jsonl"
        self.journal = RolloutJournal(
            c.path, c.iteration, trainer.extra["journal"] if c.resume else None
        )
        self.audit = c.path / "first-rollout.npz"

    def due(self, done, batch, target, epoch):
        intervals = self.study["experiment"]["measurements"]
        return (
            epoch == 1
            or done == target
            or (done - batch) * intervals // target != done * intervals // target
        )

    def record(self, worlds, batch, version):
        if version == self.study.get("design", {}).get("begin_epoch", 0):
            # A bounded reproducibility fixture. Full game actions are stored separately.
            np.savez_compressed(
                self.audit,
                **batch.raw,
                legal=batch.inputs["action_mask"],
                advantage=batch.samples["advantage"].numpy(),
                target=batch.samples["target"].numpy(),
            )
        acc = worlds.accounting
        if acc.boundaries:
            with self.events.open("a", encoding="utf-8") as out:
                for row in acc.boundaries:
                    out.write(encode(row | dict(attempt=self.c.iteration)) + "\n")
            acc.boundaries.clear()

    def finish(self, worlds, selected):
        if not selected:
            raise ValueError("no eligible validation checkpoint")
        c = self.c
        # Preserve all partial tails. The exported policy has never seen their labels.
        acc = worlds.accounting
        partial = []
        for i, q in enumerate(acc.logs):
            if worlds.history[i]:
                q.model = self.t.epoch - 1
                q.finish(acc.ticks[i], acc.drops[i], len(worlds.history[i]), "censored")
                row = q.rows[-1] | dict(
                    seed=worlds.seeds[i], slot=i, policy_version=q.model
                )
                if worlds.curriculum:
                    prefix = worlds.curriculum.prefix(i)
                    row.update(
                        start_kind=(prefix or {}).get("kind", "empty"),
                        left_censored=bool(prefix and row["cycle_id"] == 0),
                    )
                partial.append(row)
        write_json(c.path / "partial-cycles.json", partial)
        best = c.path / ("val-%04d.json" % selected["epoch"])
        rows = json.loads(best.read_bytes())
        if any(
            row["model_version"] != f"{c.req.job_id}-{selected['epoch']}"
            for row in rows
        ):
            raise ValueError("validation identity")
        shutil.copyfile(best, c.path / "scores.json")
        for kind, name in (
            ("scores", "scores.json"),
            ("metrics", "epochs.jsonl"),
            ("cycles", self.events.name),
            ("censored", "partial-cycles.json"),
            ("rollout", self.audit.name),
            ("latest", "latest.pt"),
            ("best", "best.pt"),
        ):
            c.output(kind, name)
