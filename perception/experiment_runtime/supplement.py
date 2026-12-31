"""A validation-only mixed detector fit. The ordinary locked images stay inaccessible."""

import json
import random
from contextlib import closing

import numpy as np
import torch

from perception.data.dataset import WindowDataset
from perception.data.rare import replay_tasks
from perception.data.schemas import digest, write_json
from perception.inference.web_panel import is_web
from perception.training import checkpoint as cp
from perception.training.progress import Progress
from perception.training.supplement import assess, optimizer_for, rank, train_epoch
from perception.training.train import configure

from .holdout import parent
from .store import Store
from .vision import monotone


def datasets(c, e, p, base):
    with closing(Store(readonly=True)) as db:
        original, _ = parent(db, e["dataset"], "vision-dataset", e["base"])
        meta = db.artifact(c.req.dataset_id)
        supplement, job = parent(db, c.req.dataset_id, "vision-rare", meta["hash"])
        q = db.request(job)
        if (
            q.config_id != e["collection"]
            or q.dataset_id != e["dataset"]
            or c.input("dataset") != supplement
        ):
            raise ValueError("unapproved supplement")
    train, val = [], []
    occupied = set()
    for path in (original, supplement):
        t, v = [
            WindowDataset(path.parent, part, base["size"], augment=part == "train")
            for part in ("train", "val")
        ]
        m = t.manifest
        if (
            not len(t)
            or not len(v)
            or t.profile != p
            or v.profile != p
            or not is_web(p)
            or m["board_size"] != [256, 384]
            or t.hash != v.hash
            or any(
                ep["split"] != part
                for ds, part in ((t, "train"), (v, "val"))
                for ep in ds.episodes
            )
        ):
            raise ValueError("camera or partition mismatch")
        rows = [
            json.loads(r) for r in t.checked("episodes.jsonl").read_text().splitlines()
        ]
        if path == supplement:
            expected = replay_tasks(
                m["replays"], m["windows_per_episode"], m["windows"]
            )
            if (
                m["splits"]["test"]
                or len(rows) != len(expected)
                or m["windows"] > 400
                or any(
                    r[k] != v
                    for r, ref in zip(rows, expected, strict=True)
                    for k, v in ref.items()
                )
            ):
                raise ValueError("rare training games changed")
        for r in rows:
            if r["seed"] in occupied:
                raise ValueError("episode reuse")
            occupied.add(r["seed"])
        train.append(t)
        val.append(v)
    return train, val


def compact(r):
    a, b = r["ordinary"], r["late"]
    return dict(
        f1=a["f1"],
        small_recall=a["small"],
        center_distance_px_mae=a["center_px"],
        late_f1=b["f1"],
        late_small=b["small"],
        tier9_f1=b["classes"]["9"]["f1"],
        tier10_f1=b["classes"]["10"]["f1"],
    )


def run(c):
    study = c.options["study"]
    e = study["experiment"]
    device = c.options["device"]
    configure(device)
    pulse = Progress(c.path, device)
    seed = c.req.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "mps":
        torch.mps.manual_seed(seed)
    path = c.input("checkpoint")
    if digest(path) != e["detector"] or not path.name.endswith(".weights.pt"):
        raise ValueError("unapproved frozen detector")
    net, p, state = cp.inference_model(path, "cpu")
    inference = state["inference"]
    base = state["baseline"]
    if (
        state["identity"]["dataset_hash"] != e["base"]
        or base["size"] != [128, 192]
        or not inference["calibrated"]
        or inference.get("panel") != "web"
        or p.types != 11
    ):
        raise ValueError("mismatched camera parent")
    train, val = datasets(c, e, p, base)
    identity = cp.identity(study, train[1]) | dict(
        parent=e["detector"],
        ordinary=e["base"],
        config=c.req.config_hash,
        training_seed=seed,
        ordinary_splits=state["identity"]["split_hashes"],
        method="mixed-dense-v1",
    )
    net.to(device)
    opt = optimizer_for(net, e)
    latest = c.path / "latest.pt"
    best_path = c.path / "selected.weights.pt"
    start = 1
    best = None
    best_epoch = None
    summaries = {}
    epoch = 0

    def signal(stage, current, total):
        if c.stopping():
            raise InterruptedError
        c.progress(
            stage,
            current,
            total,
            "batches" if stage == "rare_train" else "windows",
            epoch=epoch,
        )
        pulse.send(
            phase=stage,
            epoch=epoch,
            step=max(0, epoch - 1) * e["steps"]
            + (current if stage == "rare_train" else e["steps"] * int(epoch != 0)),
        )

    def validate():
        return assess(
            net,
            val,
            device,
            inference["threshold"],
            e["batch"],
            lambda i, n: signal("rare_val", i, n),
        )

    def snapshot():
        step = epoch * e["steps"]
        record = dict(
            model=net.state_dict(),
            identity=identity,
            optimizer=opt.state_dict(),
            epoch=epoch,
            step=step,
            rng=cp.rng_state(device),
            best=best,
            best_epoch=best_epoch,
            best_hash=digest(best_path) if best is not None else None,
            summaries=summaries,
        )
        cp.save(latest, record)
        c.checkpoint("rare_fit", dict(epoch=epoch, step=step, sha=digest(latest)))

    if c.resume:
        if c.resume["stage"] != "rare_fit" or digest(latest) != c.resume["data"]["sha"]:
            raise ValueError("resume pin mismatch")
        r = cp.load_run(latest)
        if (
            r["identity"] != identity
            or r["epoch"] != c.resume["data"]["epoch"]
            or r["step"] != r["epoch"] * e["steps"]
            or (r["best"] is not None and r["best_hash"] != digest(best_path))
        ):
            raise ValueError("changed fit")
        net.load_state_dict(r["model"])
        opt.load_state_dict(r["optimizer"])
        cp.restore_rng(r["rng"])
        best, best_epoch, summaries = r["best"], r["best_epoch"], r["summaries"]
        start = r["epoch"] + 1
        del r
    else:
        summaries["0"] = validate()
        snapshot()
    initial = summaries["0"]
    for epoch in range(start, e["epochs"] + 1):
        metrics = train_epoch(
            net,
            opt,
            train,
            device,
            e,
            base,
            seed + epoch * 1000003,
            lambda i, n: signal("rare_train", i, n),
        )
        if epoch % e["interval"] == 0 or epoch == e["epochs"]:
            scores = validate()
            summaries[str(epoch)] = scores
            metrics.update(compact(scores))
            key = rank(scores, initial, study["selection"], e)
            if key is not None and (best is None or key > best):
                best = key
                best_epoch = epoch
                adjusted = inference | dict(
                    confidence_map=monotone(scores["calibration"])
                )
                cp.save(
                    best_path,
                    dict(
                        model=net.state_dict(),
                        identity=identity,
                        baseline=base,
                        source=state["source"],
                        revision=c.req.git_commit,
                        inference=adjusted,
                        epoch=epoch,
                        step=epoch * e["steps"],
                    ),
                )
        row = dict(epoch=epoch, step=epoch * e["steps"], **metrics)
        with (c.path / "epochs.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        pulse.send(force=True, phase="rare_train", **row)
        c.progress("rare_train", epoch, e["epochs"], "epochs", force=True, **row)
        snapshot()
    if best is not None:
        _, profile, restored = cp.inference_model(best_path, "cpu")
        if (
            profile != p
            or restored["identity"] != identity
            or restored["epoch"] != best_epoch
        ):
            raise ValueError("wrong selected model")
        c.output("vision-model", best_path.name)
    write_json(
        c.path / "mixed.json",
        dict(
            train_sizes=list(map(len, train)),
            val_sizes=list(map(len, val)),
            identity=identity,
            validation=summaries,
            selected_epoch=best_epoch,
            detector_threshold=inference["threshold"],
        ),
    )
    c.output("vision-metrics", "mixed.json")
    c.output("metrics", "epochs.jsonl")
    c.output("training-state", latest.name)
    final = summaries[str(best_epoch or e["epochs"])]
    return dict(
        step=e["steps"] * e["epochs"],
        samples=e["batch"] * e["steps"] * e["epochs"],
        selected_epoch=best_epoch,
        eligible=bool(best),
        before=compact(initial),
        **compact(final),
    )
