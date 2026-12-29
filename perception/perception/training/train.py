import json
import math
import os
import random
import signal
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

from ..data.collate import batch_to
from ..data.dataset import WindowDataset
from ..data.schemas import write_json
from ..models.decoder import decode
from ..models.loss import losses
from ..models.model import PerceptionModel
from . import checkpoint as cp
from .evaluate import evaluate


def configure(device):
    torch.set_num_threads(3)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable on this runtime")
        torch.mps.set_per_process_memory_fraction(0.40)
    elif device != "cpu":
        raise ValueError("supported devices: cpu, mps")


def config_at(path):
    config = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load(Path(config["model"]).read_text())
    if "size" in config:
        base["size"] = config["size"]
    return config, base


def preflight(ds, baseline, config, output, stop):
    n = min(len(ds), config["preflight_samples"])
    if n < 32:
        raise ValueError(
            "training preflight requires 32 train windows; generate more episodes"
        )
    subset = Subset(ds, np.linspace(0, len(ds) - 1, n, dtype=int).tolist())
    loader = DataLoader(subset, batch_size=config["batch"], num_workers=0)
    model = PerceptionModel(ds.profile).to(config["device"])
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])

    def probe():
        model.eval()
        with torch.no_grad():
            return np.mean(
                [
                    float(losses(model(**x), y, baseline["loss"])[0])
                    for batch in loader
                    for x, y in [batch_to(batch, config["device"])]
                ]
            )

    before = probe()
    iterator = iter(loader)
    for _ in range(config["preflight_steps"]):
        if stop():
            raise InterruptedError("stopped during preflight")
        batch = next(iterator, None)
        if batch is None:
            iterator = iter(loader)
            batch = next(iterator)
        x, y = batch_to(batch, config["device"])
        model.train()
        opt.zero_grad()
        loss, _ = losses(model(**x), y, baseline["loss"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    after = probe()
    with torch.no_grad():
        x, _ = next(iter(loader))
        out = model(**batch_to(x, config["device"]))
        objects, _ = decode(out, ds.geometry, baseline["threshold"])
        image = Image.fromarray(
            (x["board"][0, -1].permute(1, 2, 0).numpy() * 255).astype("uint8")
        )
        draw = ImageDraw.Draw(image)
        for o in objects:
            a, b = ds.geometry.project(
                o["center_xy"][0] * ds.profile.width,
                o["center_xy"][1] * ds.profile.height,
            )
            draw.ellipse((a - 2, b - 2, a + 2, b + 2), outline="white")
        image.save(output / "preflight.png")
    result = dict(
        samples=n, steps=config["preflight_steps"], loss_before=before, loss_after=after
    )
    write_json(output / "preflight.json", result)
    if not after < before:
        raise RuntimeError("preflight loss did not decrease")
    return result


def train(path, resume=None, stop_after=None, output_override=None, batch_probe=False):
    config, base = config_at(path)
    device = config["device"]
    if device == "mps" and not os.environ.get("PERCEPTION_WATCHED"):
        raise RuntimeError(
            "native training requires scripts/run_train_native.sh with external watchdog"
        )
    configure(device)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    output = Path(output_override or config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and not resume:
        raise FileExistsError("existing run; use resume or a new output directory")
    ds = WindowDataset(config["dataset"], "train", base["size"])
    val = WindowDataset(config["dataset"], "val", base["size"])
    if not len(ds) or not len(val):
        raise ValueError("training and validation require independent nonempty splits")
    ident = cp.identity(config | {"baseline": base}, ds)
    git = cp.revision()
    manifest = dict(
        identity=ident,
        config=config,
        baseline=base,
        source=ds.manifest["source"],
        revision=git,
        device=device,
        torch=str(torch.__version__),
        workers=0,
        mps_cpu_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
    )
    requested = False

    def on_term(*_):
        nonlocal requested
        requested = True

    old_handler = signal.signal(signal.SIGTERM, on_term)
    start = time.monotonic()
    try:
        model = PerceptionModel(ds.profile).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
        )
        batch, accum = config["batch"], config["accumulate"]
        num_batches = math.ceil(len(ds) / batch)
        steps = config["epochs"] * math.ceil(num_batches / accum)
        warm = min(500, int(0.05 * steps))

        def factor(step):
            if step < warm:
                return (step + 1) / warm
            return 0.5 * (
                1 + math.cos(math.pi * min(1, (step - warm) / max(1, steps - warm)))
            )

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
        epoch = cursor = step = stale = 0
        best, metric = float("inf"), None
        sums, samples_seen = Counter(), 0
        preflight_done = False
        if resume:
            state = cp.load_run(resume)
            if state.get("batch_probe"):
                raise ValueError("batch probe is diagnostic; train with a fresh run")
            preflight_done = state.get("preflight_done", True)
            if state["identity"] != ident:
                raise ValueError(
                    "checkpoint configuration, dependency, schema or dataset conflict"
                )
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            cp.restore_rng(state["rng"])
            epoch, cursor, step, stale, best, metric, samples_seen = [
                state[k]
                for k in (
                    "epoch",
                    "cursor",
                    "step",
                    "stale",
                    "best",
                    "metric",
                    "samples_seen",
                )
            ]
            sums.update(state["sums"])
            del state
        write_json(output / "run.json", manifest)

        def save(best_now=False):
            state = dict(
                **manifest,
                batch_probe=batch_probe,
                preflight_done=preflight_done,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                epoch=epoch,
                cursor=cursor,
                step=step,
                stale=stale,
                best=best,
                metric=metric,
                rng=cp.rng_state(device),
                sums=dict(sums),
                samples_seen=samples_seen,
            )
            cp.save(output / "latest.pt", state)
            if best_now:
                cp.save(output / "best.pt", state)
                cp.export(output / "best.weights.pt", state)

        if not resume:
            save()
        if resume and stop_after is not None and step >= stop_after:
            return dict(status="stopped", step=step, epoch=epoch)
        if not preflight_done and not batch_probe:
            print(
                json.dumps(preflight(ds, base, config, output, lambda: requested)),
                flush=True,
            )
            preflight_done = True
            save()
        ds.augment = True
        heartbeat = time.monotonic()
        while epoch < config["epochs"] and stale < config["patience"]:
            gen = torch.Generator().manual_seed(config["seed"] + epoch)
            perm = torch.randperm(len(ds), generator=gen).tolist()
            loader = DataLoader(
                Subset(ds, perm[cursor * batch :]),
                batch_size=batch,
                num_workers=0,
                generator=gen,
            )
            model.train()
            began = time.monotonic()
            processed = 0
            for x, y in loader:
                if cursor % accum == 0:
                    group_size = min(accum, num_batches - cursor)
                    group_samples = min(group_size * batch, len(ds) - cursor * batch)
                x, y = batch_to((x, y), device)
                n = len(x["board"])
                loss, parts = losses(model(**x), y, base["loss"])
                (loss * n / group_samples if not batch_probe else loss).backward()
                samples_seen += n
                processed += n
                sums.update(
                    {
                        k: float(v.detach()) * n
                        for k, v in (parts | {"total": loss}).items()
                    }
                )
                sums["collisions"] += float(y["collisions"].sum())
                cursor += 1
                if cursor % accum and cursor < num_batches and not batch_probe:
                    continue
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                if requested or stop_after and step >= stop_after or batch_probe:
                    save()
                    return dict(
                        status="stopped",
                        step=step,
                        epoch=epoch,
                        loss=float(loss.detach()),
                        samples_per_second=processed / (time.monotonic() - began),
                    )
                if step % config["save_steps"] == 0:
                    save()
                if time.monotonic() - heartbeat >= 30:
                    print(
                        json.dumps(
                            dict(
                                epoch=epoch,
                                step=step,
                                loss=float(loss.detach()),
                                metal_driver=torch.mps.driver_allocated_memory()
                                if device == "mps"
                                else None,
                            )
                        ),
                        flush=True,
                    )
                    heartbeat = time.monotonic()
            train_seconds = max(0.001, time.monotonic() - began)
            model.eval()
            val_sums = Counter()
            with torch.no_grad():
                for x, y in DataLoader(val, batch_size=batch):
                    if requested:
                        save()
                        return dict(status="stopped", step=step, epoch=epoch)
                    x, y = batch_to((x, y), device)
                    total, parts = losses(model(**x), y, base["loss"])
                    val_sums.update(
                        {
                            k: float(v) * len(x["board"])
                            for k, v in (parts | {"total": total}).items()
                        }
                    )
            metric = val_sums["total"] / len(val)
            reports = evaluate(
                model, val, base, device, (0.025,), stop=lambda: requested
            )
            if not reports:
                save()
                return dict(status="stopped", step=step, epoch=epoch)
            report = reports[0]
            epoch += 1
            row = dict(
                epoch=epoch,
                step=step,
                train={k: v / samples_seen for k, v in sums.items()},
                val={k: v / len(val) for k, v in val_sums.items()},
                detection=report,
                samples_per_second=processed / train_seconds,
                wall_seconds=time.monotonic() - start,
                rss=psutil.Process().memory_info().rss,
                device=device,
                metal_driver=torch.mps.driver_allocated_memory()
                if device == "mps"
                else None,
            )
            print(json.dumps(row), flush=True)
            with (output / "epochs.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            better = metric < best
            best, stale = min(best, metric), 0 if better else stale + 1
            cursor, samples_seen, sums = 0, 0, Counter()
            save(better)
            if requested:
                break
        return dict(
            status="stopped" if requested else "finished",
            epoch=epoch,
            step=step,
            best_val_loss=best,
        )
    except (RuntimeError, MemoryError, InterruptedError) as e:
        write_json(
            output / "failure.json",
            dict(error=str(e), elapsed=time.monotonic() - start),
        )
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)


if __name__ == "__main__":
    import sys

    from ..cli import main

    main(["train", *sys.argv[1:]])
