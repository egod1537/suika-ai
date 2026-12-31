import gc
import json
import math
import os
import platform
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
from .evaluate import evaluate, validation_loss
from .progress import Progress, Timing, batches, device_memory, queue_depth
from .resource_guard import classified_error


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
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    initial_weight = next(model.parameters()).detach().clone()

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
    delta = float((next(model.parameters()).detach() - initial_weight).abs().max())
    result = dict(
        samples=n,
        steps=config["preflight_steps"],
        loss_before=before,
        loss_after=after,
        max_stem_update=delta,
        finite_gradients=True,
        decoded_objects=len(objects),
    )
    write_json(output / "preflight.json", result)
    if not 0 < delta or not after < before:
        raise RuntimeError("preflight loss did not decrease")
    return result


def train(
    path,
    resume=None,
    stop_after=None,
    output_override=None,
    batch_probe=False,
    pilot=False,
):
    config, base = config_at(path)
    device = config["device"]
    if device == "mps" and (
        os.getenv("PERCEPTION_WATCHED") != "1"
        or os.getppid() != int(os.getenv("PERCEPTION_PARENT_PID", "-1"))
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise RuntimeError(
            "native training requires scripts/run_train_native.sh with external watchdog"
        )
    output = Path(output_override or config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and not resume:
        raise FileExistsError("existing run; use resume or a new output directory")
    if resume and Path(resume).resolve().parent != output.resolve():
        raise ValueError("resume must use its original run directory")
    requested = False

    def on_term(*_):
        nonlocal requested
        requested = True

    old_handler = signal.signal(signal.SIGTERM, on_term)
    start = time.perf_counter()
    try:
        configure(device)
        progress = Progress(output, device)
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])

        def initializing():
            if requested:
                raise InterruptedError("stop during dataset initialization")
            progress.send(phase="cache")

        args = dict(
            cache_root=config.get("cache"),
            progress=initializing,
            bounded=config.get("bounded_reads", False),
        )
        ds = WindowDataset(config["dataset"], "train", base["size"], **args)
        val = WindowDataset(config["dataset"], "val", base["size"], **args)
        if not len(ds) or not len(val):
            raise ValueError(
                "training and validation require independent nonempty splits"
            )
        if ds.hash != val.hash:
            raise ValueError("dataset changed during initialization")
        batch, accum, workers = (
            config["batch"],
            config["accumulate"],
            config.get("workers", 0),
        )
        if (
            min(batch, accum, config["epochs"], config["save_steps"]) < 1
            or not 0 <= workers <= 2
        ):
            raise ValueError("invalid training bounds")
        if batch_probe or pilot:
            if resume:
                raise ValueError("diagnostics require a fresh run")
        ident = cp.identity(config | {"baseline": base}, ds)
        manifest = dict(
            identity=ident,
            config=config,
            baseline=base,
            source=ds.manifest["source"],
            revision=ident["revision"],
            device=device,
            python=platform.python_version(),
            platform=platform.platform(),
            torch=str(torch.__version__),
            workers=workers,
            seed=config["seed"],
            threads=torch.get_num_threads(),
            interop=torch.get_num_interop_threads(),
            mps_fraction=0.40 if device == "mps" else None,
            mps_cpu_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
            validation_metric="val_total_loss_min",
            train_windows=len(ds),
            val_windows=len(val),
        )
        model = PerceptionModel(ds.profile).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
        )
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
        epoch = cursor = step = stale = samples_seen = 0
        best, metric = float("inf"), None
        sums = Counter()
        preflight_done = False
        if resume:
            state = cp.load_run(resume)
            if state.get("batch_probe") or state.get("pilot"):
                raise ValueError("diagnostic checkpoint is not resumable")
            if state["identity"] != ident or state["revision"] != manifest["revision"]:
                raise ValueError(
                    "checkpoint revision, configuration, dependency, schema or dataset conflict"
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
            if cursor > num_batches or (cursor % accum and cursor != num_batches):
                raise ValueError("unsafe accumulation boundary")
            sums.update(state["sums"])
            preflight_done = state["preflight_done"]
            del state
        write_json(output / "run.json", manifest)
        with (output / "launches.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        started=time.time(),
                        epoch=epoch,
                        step=step,
                        resume=bool(resume),
                        stage=progress.values["stage"],
                    )
                )
                + "\n"
            )
        last_saved = 0.0

        def save(best_now=False):
            nonlocal last_saved
            state = dict(
                **manifest,
                batch_probe=batch_probe,
                pilot=pilot,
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
                sums={k: float(v) for k, v in sums.items()},
                samples_seen=samples_seen,
            )
            cp.save(output / "latest.pt", state)
            if best_now:
                cp.save(output / "best.pt", state)
                cp.export(output / "best.weights.pt", state)
            last_saved = time.perf_counter()

        def finish(status, **metrics):
            info = dict(
                status=status,
                epoch=epoch,
                step=step,
                best_val_loss=best if math.isfinite(best) else None,
                wall_seconds=time.perf_counter() - start,
                **metrics,
                **device_memory(device),
            )
            write_json(output / "metrics.json", info)
            progress.send(
                force=True, epoch=epoch, step=step, phase=status, queue_depth=0
            )
            return info

        def stop_probe():
            progress.send(phase="overfit", step=step, epoch=epoch)
            return requested

        if not resume:
            save()
        else:
            last_saved = time.perf_counter()
        if resume and stop_after is not None and step >= stop_after:
            return finish("stopped")
        if not preflight_done and not batch_probe and not pilot:
            print(
                json.dumps(preflight(ds, base, config, output, stop_probe)), flush=True
            )
            if device == "mps":
                # Drop only allocations of the discarded overfit network.
                gc.collect()
                torch.mps.synchronize()
                torch.mps.empty_cache()
            preflight_done = True
            save()
        ds.augment = config.get("augment", True) and not batch_probe
        progress.send(force=True, step=step, epoch=epoch, phase="training")
        while epoch < config["epochs"] and stale < config["patience"]:
            gen = torch.Generator().manual_seed(config["seed"] + epoch)
            perm = torch.randperm(len(ds), generator=gen).tolist()
            ds.augmentation_seed = (config["seed"] << 32) + epoch * len(ds)
            loader = batches(ds, perm[cursor * batch :], batch, workers, gen)
            model.train()
            clock = Timing(device)
            iterator = iter(loader)
            pending = Counter()
            pending_samples = pending_batches = 0
            while cursor + pending_batches < num_batches:
                if requested:
                    # Partial groups were never committed. Replay from cursor on resume.
                    opt.zero_grad(set_to_none=True)
                    save()
                    return finish("stopped", timing=clock.report())
                t = time.perf_counter()
                x, y = next(iterator)
                clock.wait += time.perf_counter() - t
                if requested:
                    opt.zero_grad(set_to_none=True)
                    save()
                    return finish("stopped", timing=clock.report())
                group_samples = min(accum * batch, len(ds) - cursor * batch)
                x, y = batch_to((x, y), device)
                n = len(x["board"])
                if batch_probe:
                    initial = next(model.parameters()).detach().clone()
                t = time.perf_counter()
                loss, parts = losses(model(**x), y, base["loss"])
                (loss if batch_probe else loss * n / group_samples).backward()
                clock.compute += time.perf_counter() - t
                pending_samples += n
                pending_batches += 1
                pending.update(
                    {k: v.detach() * n for k, v in (parts | {"total": loss}).items()}
                )
                pending["collisions"] += y["collisions"].detach().sum()
                if pending_samples < group_samples and not batch_probe:
                    continue
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                cursor += pending_batches
                clock.steps += 1
                clock.samples += pending_samples
                samples_seen += pending_samples
                sums.update(pending)
                pending = Counter()
                pending_samples = pending_batches = 0
                if pilot and step == 3:
                    clock.reset()
                now = time.perf_counter()
                rate = clock.samples / max(0.001, now - clock.start)
                if now - progress.last >= 10:
                    loss_value = float(loss.detach())
                    if not math.isfinite(loss_value):
                        raise FloatingPointError("nonfinite training loss")
                    progress.send(
                        epoch=epoch,
                        step=step,
                        phase="training",
                        samples_s=rate,
                        queue_depth=queue_depth(iterator, workers),
                        loss=loss_value,
                        eta=(min(steps, stop_after or steps) - step)
                        * accum
                        * batch
                        / rate
                        if rate
                        else None,
                    )
                if requested or (stop_after and step >= stop_after) or batch_probe:
                    timing = clock.report()
                    values = dict(
                        loss=float(loss.detach()),
                        timing=timing,
                        samples_per_second=timing["samples_per_second"],
                    )
                    if batch_probe:
                        with torch.no_grad():
                            post = losses(model(**x), y, base["loss"])[0]
                            update = float(
                                (next(model.parameters()) - initial).abs().max()
                            )
                            if not update > 0 or not math.isfinite(float(post)):
                                raise FloatingPointError(
                                    "invalid loss or unchanged batch weights"
                                )
                            values.update(
                                loss_after=float(post), max_stem_update=update
                            )
                    if pilot and not requested:
                        values["pilot_val_loss"] = validation_loss(
                            model, val, batch, device, base, limit=32
                        )["total"]
                    save()
                    return finish("stopped", **values)
                if step % config["save_steps"] == 0 or now - last_saved >= 180:
                    t = time.perf_counter()
                    save()
                    clock.write += time.perf_counter() - t
            del iterator, loader
            timing = clock.report()

            def val_stop():
                progress.send(epoch=epoch, step=step, phase="validation", queue_depth=0)
                return requested

            progress.send(
                force=True, epoch=epoch, step=step, phase="validation", queue_depth=0
            )
            val_start = time.perf_counter()
            if ds.packed:
                from .evaluate import validation_report

                report, totals = validation_report(
                    model, val, base, device, batch, val_stop
                )
            else:
                totals = validation_loss(model, val, batch, device, base, stop=val_stop)
                reports = (
                    evaluate(model, val, base, device, (0.025,), stop=val_stop)
                    if totals
                    else []
                )
                report = reports[0] if reports else None
            if report is None or requested:
                save()
                return finish("stopped", timing=timing)
            metric = totals["total"]
            if not math.isfinite(metric):
                raise FloatingPointError("nonfinite validation loss")
            epoch += 1
            row = dict(
                epoch=epoch,
                step=step,
                train={k: float(v) / samples_seen for k, v in sums.items()},
                val=totals,
                detection=report,
                samples_per_second=timing["samples_per_second"],
                timing=timing,
                validation_s=time.perf_counter() - val_start,
                wall_seconds=time.perf_counter() - start,
                rss=psutil.Process().memory_info().rss,
                device=device,
                metal_driver=device_memory(device).get("driver_allocated_memory"),
            )
            print(
                json.dumps(
                    {k: row[k] for k in ("epoch", "step", "samples_per_second", "val")}
                    | {"f1": report["f1"]}
                ),
                flush=True,
            )
            better = metric < best
            best, stale = min(best, metric), 0 if better else stale + 1
            cursor, samples_seen, sums = 0, 0, Counter()
            save(better)
            with (output / "epochs.jsonl").open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            progress.send(
                force=True,
                epoch=epoch,
                step=step,
                phase="training",
                samples_s=timing["samples_per_second"],
                eta=max(0, min(steps, stop_after or steps) - step)
                * (timing["seconds"] + row["validation_s"])
                / max(1, timing["steps"]),
            )
            if requested:
                break
        return finish(
            "stopped" if requested else "finished",
            early_stopping=stale >= config["patience"],
        )
    except InterruptedError:
        if requested:
            return dict(status="stopped", phase="preflight")
        raise
    except Exception as exc:
        write_json(
            output / "failure.json",
            dict(
                reason=classified_error(exc),
                error=str(exc)[:500],
                elapsed=time.perf_counter() - start,
            ),
        )
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)


if __name__ == "__main__":
    import sys

    from ..cli import main

    main(["train", *sys.argv[1:]])
