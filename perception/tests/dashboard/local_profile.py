"""Measure one authenticated Overview reader on the Mac. No job mutations.

Only numeric summaries leave the process. Includes decoded API and WebSocket
payloads. It excludes handshakes, headers, static assets and browser rendering.
"""

import json
import math
import time
import uuid
from collections import defaultdict

import httpx
from websockets.sync.client import connect

from experiment_runtime.paths import BLOCK
from experiment_runtime.supervisor import host
from research_dashboard.auth import COOKIE, LOCAL, issue_ticket

INTERVALS = {"health": 9.0, "overview": 5.5, "experiments": 8.0}
DURATION = 54


def stats(samples):
    if not samples:
        return dict(n=0)
    x = sorted(samples)
    if not all(math.isfinite(v) and v >= 0 for v in x):
        raise ValueError("invalid sample")
    return dict(
        n=len(x),
        mean=round(sum(x) / len(x), 3),
        p50=round(x[math.ceil(len(x) * 0.50) - 1], 3),
        p95=round(x[math.ceil(len(x) * 0.95) - 1], 3),
        peak=round(x[-1], 3),
    )


def guard():
    if BLOCK.exists() or host()["pressure"] != 1:
        raise RuntimeError("resource stop")


def profile(client, initial):
    if initial["auth"] != "ssh" or initial["viewers"] >= 7:
        raise RuntimeError("no viewer capacity")
    first = {}
    sizes = defaultdict(list)
    delays = defaultdict(list)
    measures = defaultdict(list)
    latest = {}

    def poll(name, warm=False):
        start = time.monotonic()
        suffix = "?compact=1" if name == "profiles" else ""
        if name == "experiments" and not warm:
            suffix = "?since=" + str(latest["experiments"]["cursor"])
        reply = client.get("/api/v1/" + name + suffix)
        reply.raise_for_status()
        ms = (time.monotonic() - start) * 1000
        n = len(reply.content)
        result = reply.json()
        latest[name] = result
        if warm:
            first[name] = dict(ms=round(ms, 3), decoded_bytes=n)
        else:
            delays[name].append(ms)
            sizes[name].append(n)
            if name == "health":
                for k in ("cpu_one_core", "rss", "viewers"):
                    measures[k].append(result[k])
                measures["disconnected"].append(int(not result["connected"]))
            elif name == "experiments":
                measures["changed"].append(len(result["items"]))
                if result["more"]:
                    raise RuntimeError("reader cannot keep up")
            else:
                measures["stale"].append(int(result["stale"]))

    for name in ("overview", "experiments", "profiles"):
        poll(name, True)
    seq = latest["overview"]["seq"]
    url = LOCAL.replace("http://", "ws://") + "/ws/v1/events?after_seq=" + str(seq)
    token = client.cookies[COOKIE]
    with connect(
        url,
        origin=LOCAL,
        additional_headers={"Cookie": COOKIE + "=" + token},
        open_timeout=4,
        close_timeout=2,
        max_size=1 << 20,
        max_queue=8,
        proxy=None,
    ) as ws:
        guard()
        start = time.monotonic()
        end = start + DURATION
        next_at = {name: start + period for name, period in INTERVALS.items()}
        while time.monotonic() < end:
            for name, period in INTERVALS.items():
                if time.monotonic() >= next_at[name]:
                    guard()
                    poll(name)
                    next_at[name] = time.monotonic() + period
            delay = min(end, *next_at.values()) - time.monotonic()
            if delay <= 0:
                continue
            try:
                raw = ws.recv(timeout=delay, decode=False)
            except TimeoutError:
                continue
            now = time.monotonic_ns()
            sizes["ws"].append(len(raw))
            page = json.loads(raw)
            for e in page["events"]:
                if e["event_id"] <= seq:
                    raise ValueError("nonmonotone event")
                seq = e["event_id"]
                delays["event_age"].append((now - e["monotonic_ns"]) / 1e6)
            if page["cursor"] != seq:
                raise ValueError("event cursor")
        elapsed = time.monotonic() - start
    if not sizes.get("ws") or not delays.get("event_age"):
        raise RuntimeError("no events received")
    result = dict(elapsed_s=round(elapsed, 3), first=first)
    for k, v in (("decoded_bytes", sizes), ("ms", delays), ("metrics", measures)):
        result[k] = {name: stats(data) for name, data in v.items()}
    result["payload_bytes_s"] = round(sum(sum(x) for x in sizes.values()) / elapsed, 3)
    return result


def main():
    guard()
    headers = {"Origin": LOCAL}
    with httpx.Client(
        base_url=LOCAL, timeout=4, trust_env=False, follow_redirects=False
    ) as c:
        if c.get("/api/v1/experiments").status_code != 401:
            raise RuntimeError("operator authentication required")
        auth = c.post("/session", data={"ticket": issue_ticket()}, headers=headers)
        if auth.status_code != 303:
            raise RuntimeError("no session")
        entry = c.get("/api/v1/health").raise_for_status().json()
        try:
            result = profile(c, entry)
        finally:
            h = headers | {
                "X-CSRF-Token": entry["csrf"],
                "Idempotency-Key": uuid.uuid4().hex,
            }
            c.post("/api/v1/logout", headers=h, json={}).raise_for_status()
        if c.get("/api/v1/experiments").status_code != 401:
            raise RuntimeError("session remains active")
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Authentication and request values must never appear in terminal output.
        raise SystemExit(
            "Console profile stopped (" + type(exc).__name__ + ")"
        ) from None
