"""Serial, time-boxed FP32 MPS pilot. Each candidate is a new supervised job."""

import json
import math
import re
import time
from pathlib import Path

import yaml

from ..data.schemas import write_json
from .resource_guard import FRACTION, GIB, job


def choose(rows):
    valid = [
        r
        for r in rows
        if r["safe"] and math.isfinite(r["val_loss"]) and r["samples_s"] > 0
    ]
    if not valid:
        raise RuntimeError("no measured safe candidate")
    best = None
    for row in sorted(valid, key=lambda r: (r["workers"], r["batch"])):
        if row["val_loss"] > min(r["val_loss"] for r in valid) * 1.1:
            continue
        if best is None or row["samples_s"] > 1.05 * best["samples_s"]:
            best = row
    if not best:
        raise RuntimeError("no stable candidate")
    return best


def _rows(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def summarize(run, batch, workers):
    root = Path("runtime/runs") / run
    metrics = json.loads((root / "metrics.json").read_bytes())
    resources = _rows(root / "resource.jsonl")
    logs = _rows(root / "progress.jsonl")
    time_info = metrics["timing"]
    peak = max(r["driver_allocated_memory"] for r in logs)
    peak_rss = max([r["rss"] for r in logs] + [r["max_rss"] for r in resources])
    tree = max(peak_rss, max(r["rss_tree"] for r in resources))
    swap = max(r["swap_delta"] for r in resources)
    limit = min(6 * GIB, FRACTION * metrics["recommended_max_memory"])
    pressure = max(r["pressure"] for r in resources)
    return dict(
        run=run,
        batch=batch,
        workers=workers,
        accumulate=16 // batch,
        samples_s=time_info["samples_per_second"],
        step_ms=time_info["step_ms"],
        wait_ratio=time_info["io_wait_ratio"],
        measured_samples=time_info["samples"],
        compute_submit_s=time_info["forward_backward_submit_s"],
        val_loss=metrics["pilot_val_loss"],
        driver=peak,
        limit=limit,
        tree=tree,
        peak_rss=peak_rss,
        swap_delta=swap,
        pressure=pressure,
        safe=pressure == 1
        and swap < GIB * 0.5
        and peak < limit * 0.85
        and peak_rss < 4 * GIB
        and tree < 6 * GIB,
    )


def tune(run, config, seconds=600, steps=18, max_batch=16, max_workers=2):
    if (
        not re.fullmatch("[A-Za-z0-9_-]{1,52}", run)
        or not 6 <= steps <= 25
        or not 30 <= seconds <= 600
        or max_batch not in (2, 4, 8, 16)
        or max_workers not in (0, 1, 2)
    ):
        raise ValueError("invalid pilot limits")
    path = Path("runtime/tuning") / run
    path.mkdir(parents=True, exist_ok=False)
    seed = yaml.safe_load(Path(config).read_bytes())
    start = time.monotonic()
    rows = []

    def save(status, selected=None):
        data = dict(
            run=run,
            status=status,
            elapsed=time.monotonic() - start,
            steps=steps,
            warmup=3,
            precision="fp32",
            max_batch=max_batch,
            max_workers=max_workers,
            rows=rows,
            selected=selected,
        )
        write_json(path / "tuning.json", data)
        return data

    def candidate(batch, workers):
        remaining = seconds - (time.monotonic() - start)
        if remaining < max(30, 1.5 * max((r["wall"] for r in rows), default=0)):
            return False
        if (path / "stop").exists():
            raise InterruptedError("user_stop")
        name = f"{run}-b{batch}-w{workers}"
        file = path / f"{name}.yaml"
        file.write_text(
            yaml.safe_dump(
                seed | dict(batch=batch, accumulate=16 // batch, workers=workers)
            )
        )
        at = time.monotonic()
        job("start", name, "pilot", str(file), seconds=int(remaining) - 10, steps=steps)
        while True:
            status = job("status", name)
            if not status["running"]:
                break
            if (path / "stop").exists() or time.monotonic() - start >= seconds - 2:
                job("stop", name)
            time.sleep(0.5)
        end = status["guard"]
        if not end or end["reason"] != "completed" or end["exit_code"] != 0:
            raise RuntimeError(f"candidate stopped: {end}")
        row = summarize(name, batch, workers)
        row["wall"] = time.monotonic() - at
        rows.append(row)
        save("running")
        print(json.dumps(row), flush=True)
        if not row["safe"]:
            raise RuntimeError("pilot lost resource headroom")
        return True

    save("running")
    try:
        for b in (2, 4, 8):
            if b > max_batch or not candidate(b, 0):
                break
        winner = choose(rows)
        if (
            max_batch == 16
            and winner["batch"] == 8
            and winner["driver"] < winner["limit"] * 0.35
            and winner["peak_rss"] < 2 * GIB
            and winner["swap_delta"] < 0.1 * GIB
        ):
            candidate(16, 0)
            winner = choose(rows)
        for w in range(1, max_workers + 1):
            if not candidate(winner["batch"], w):
                break
        winner = choose(rows)
        recipe = seed | {k: winner[k] for k in ("batch", "accumulate", "workers")}
        (path / "selected.yaml").write_text(yaml.safe_dump(recipe))
        return save("completed", winner)
    except BaseException:
        save("stopped")
        raise
