"""Read-only comparison of watchdog samples, kept separate from task outcomes."""

import json
import math
from collections import Counter
from hashlib import sha256
from statistics import median

from .paths import confined, run_dir
from .studies import fingerprint
from .telemetry import PRESSURE

MAX_BYTES = 16 << 20


def values(rows, key):
    result = []
    for item in rows:
        v = item.get(key)
        if v is None:
            continue
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError(f"invalid resource metric {key}")
        result.append(v)
    return result


def metrics(rows):
    """Summarize actual samples. Do not infer peaks between measurements."""
    times = values(rows, "at")
    gaps = [t - p for p, t in zip(times, times[1:])]
    if any(t < 0 for t in gaps):
        raise ValueError("non-monotonic telemetry")
    pressure = Counter(PRESSURE.get(r.get("pressure"), "unknown") for r in rows)
    cpu = values(rows, "cpu_one_core")
    swap = values(rows, "swap")
    return dict(
        samples=len(rows),
        first_sample=min(times, default=None),
        last_sample=max(times, default=None),
        median_interval_s=median(gaps) if gaps else None,
        max_interval_s=max(gaps, default=None),
        pressure_normal=pressure["normal"],
        pressure_warning=pressure["warning"],
        pressure_critical=pressure["critical"],
        pressure_unknown=pressure["unknown"],
        swap_min=min(swap, default=None),
        swap_max=max(swap, default=None),
        swap_peak_delta=max(values(rows, "swap_delta"), default=None),
        disk_min=min(values(rows, "disk"), default=None),
        peak_rss=max(values(rows, "max_rss") + values(rows, "rss_tree"), default=None),
        peak_mps_driver=max(values(rows, "driver_allocated_memory"), default=None),
        peak_mps_tensors=max(values(rows, "current_allocated_memory"), default=None),
        peak_processes=max(values(rows, "processes"), default=None),
        cpu_core_pct_median=median(cpu) if cpu else None,
        cpu_core_pct_peak=max(cpu, default=None),
        host_cpu_pct_peak=max(values(rows, "cpu"), default=None),
        load_1m_peak=max(values(rows, "load_1m"), default=None),
        load_5m_peak=max(values(rows, "load_5m"), default=None),
        load_15m_peak=max(values(rows, "load_15m"), default=None),
        host_samples=len(values(rows, "cpu")),
        ram_available_min=min(values(rows, "ram_available"), default=None),
        temperature_peak=max(values(rows, "temperature"), default=None),
        peak_queue=max(values(rows, "queue_depth"), default=None),
    )


def checked(path, expected=None):
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("missing or oversized measurement")
    raw = path.read_bytes()
    checksum = sha256(raw).hexdigest()
    if expected is not None and expected != checksum:
        raise ValueError("measurement file has changed")
    return raw, checksum


def resources(db, ids):
    if not 1 <= len(ids) <= 512 or len(ids) != len(set(ids)):
        raise ValueError("expected 1–512 distinct runs")
    out = []
    for j in ids:
        q = db.request(j)
        status = db.job(j)
        if status["state"] not in ("succeeded", "failed", "blocked", "stopped"):
            raise ValueError("only completed or stopped runs may be summarized")
        root = run_dir(j, db.root)
        a = db.artifacts(j)
        entry = {
            x["kind"]: x
            for x in a
            if x["kind"] in ("result", "manifest", "actor", "scores")
        }
        if len(entry) != sum(x["kind"] in entry for x in a):
            raise ValueError("ambiguous artifact lineage")
        path = confined(root, "resource.jsonl")
        missing = not path.exists()
        raw, pin = (b"", None) if missing else checked(path)
        complete = not raw or raw.endswith(b"\n")
        lines = raw.splitlines()
        if not complete:
            lines = lines[:-1]
        data = metrics([json.loads(s) for s in lines if s.strip()])
        elapsed = None
        if "result" in entry:
            result = json.loads(
                checked(confined(root, "result.json"), entry["result"]["hash"])[0]
            )
            if (
                result["job_id"] != j
                or result["config_id"] != q.config_id
                or result["commit"] != q.git_commit
            ):
                raise ValueError("unrelated result")
            elapsed = result["elapsed"]
        if "manifest" in entry and q.config_id.startswith("nm-"):
            meta = json.loads(
                checked(confined(root, "manifest.json"), entry["manifest"]["hash"])[0]
            )
            if meta["fingerprint"] != fingerprint(q):
                raise ValueError("manifest and request differ")
        r = q.resources
        out.append(
            dict(
                run=j,
                config=q.config_id,
                kind=q.job_type,
                seed=q.seed,
                commit=q.git_commit,
                config_sha=q.config_hash,
                trial_sha=fingerprint(q),
                state=status["state"],
                reason=status.get("reason_code"),
                workers=r.cpu_workers,
                threads=r.cpu_threads_per_worker,
                gpu_slots=r.gpu_slots,
                reserved_rss=r.estimated_rss_bytes,
                reserved_driver=r.estimated_driver_bytes,
                reserved_disk=r.estimated_disk_bytes,
                budget_s=q.limits.max_wall_seconds,
                elapsed_s=elapsed,
                telemetry_missing=missing,
                truncated_line=not complete,
                telemetry_sha=pin,
                result_sha=entry.get("result", {}).get("hash"),
                manifest_sha=entry.get("manifest", {}).get("hash"),
                actor=entry.get("actor", {}).get("id"),
                scores_sha=entry.get("scores", {}).get("hash"),
                **data,
            )
        )
    return out
