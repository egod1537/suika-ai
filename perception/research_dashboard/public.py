"""Small public scoreboard. No imports of operator routes, auth, IPC or job code."""

import asyncio
import json
import math
import os
import re
import sqlite3
import time
from contextlib import closing, suppress
from pathlib import Path

HOST = "suika.mangagaki.net"
SITE = Path(__file__).with_name("public_site")
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
RECIPES = {
    "data": r"web-capture-(?:100|1000|10000|mixed-100|mixed-10000)",
    "camera": r"web-camera-check",
    "study_check": r"nm-mps-check",
    "training": r"web-cnn-(?:train|256|pilot|batch|100)",
    "val": r"web-cnn-val",
    "test": r"web-cnn-test",
    "learning": (
        r"web-ppo-(?:cpu|mps)-(?:noise-|cache-|neighbors-(?:noise-)?)?(?:batch|100|smoke|pilot|long)"
        r"|nm-(?:a0[0-4]|a00p|a0[1-4]s|t0[1-4]|l0[12]|v01|f0[0-4]|w0(?:1[abc]|2[ab]|3[a-f]|4)|r0[1-3]|s0[1-4]|h0[1-3]|c0[12]|i01|z0[0-2]|o0[1-3]|(?:clean|noise)(?:-s02)?|neighbors)-(?:smoke|pilot|confirm|long)"
    ),
    "recheck": r"web-recheck",
    "random": r"web-random-(?:smoke|validation|promotion|test)",
    "actor": r"web-actor-(?:smoke|validation|promotion|test)",
    "rgb": r"web-rgb-(?:cpu|mps)-(?:smoke|pilot|validation|promotion|test|(?:validation|promotion|test)-[1-5])",
    "film": r"web-film-(?:clip|typical|high|quick|preview)",
    "export": r"web-export",
}
POSITION_FIELDS = " ".join(f"placement_{i:02}" for i in range(16))
SUMMARY = {
    "data": "frames windows episodes failures",
    "learning": "decisions",
    "film": "score first_decision verified_decisions video_seconds completed_episodes source_episodes",
    "training": "epoch best_val_loss",
    "val": "f1 precision recall frames can_drop_accuracy current_type_accuracy next_type_accuracy score_accuracy",
    "test": "f1 precision recall frames can_drop_accuracy current_type_accuracy next_type_accuracy score_accuracy",
    "random": "score_mean score_median episodes errors illegal terminal",
    "actor": "score_mean score_median episodes errors illegal terminal",
    "rgb": "score_mean score_median score_max episodes errors terminal illegal no_action gt_score gt_errors pairs score_drop decision_p95_ms decision_ui_accuracy max_tier_rate decisions distinct_targets tier_peak "
    + POSITION_FIELDS,
}
ACTIVE = {
    "running",
    "preflight",
    "pausing",
    "resuming",
    "starting",
    "draining",
    "cancelling",
}
UNITS = {
    "episodes",
    "decisions",
    "steps",
    "epoch",
    "epochs",
    "windows",
    "samples",
    "job",
    "frames",
    "batches",
    "games",
}


def num(v):
    if type(v) in (int, float) and -1e10 <= v <= 1e10 and math.isfinite(v):
        return round(v, 5)
    return None


def select(body, fields):
    raw = json.loads(body).get("metrics", {})
    if not isinstance(raw, dict):
        return {}
    return {
        k: v
        for k in fields.split()
        if isinstance(raw.get(k), dict) and (v := num(raw[k].get("value"))) is not None
    }


def last(db, j, kind, stage, fields):
    row = db.execute(
        "SELECT body FROM events WHERE job=? AND kind=? AND json_extract(body,'$.stage')=? ORDER BY at DESC,seq DESC LIMIT 1",
        (j, kind, stage),
    ).fetchone()
    return select(row[0], fields) if row else {}


def curve(db, j):
    raw = db.execute(
        "SELECT body FROM events WHERE job=? AND kind='metric' AND json_extract(body,'$.stage')='epoch' ORDER BY at DESC,seq DESC LIMIT 1600",
        (j,),
    )
    points = {}
    for (body,) in raw:
        p = select(body, "decisions score_mean val_score")
        if p.get("decisions", 0) > 0 and "score_mean" in p:
            points.setdefault(p["decisions"], p)
    stride = max(1, len(points) // 180)
    return [
        points[k]
        for i, k in enumerate(sorted(points))
        if i % stride == 0 or "val_score" in points[k] or i == len(points) - 1
    ]


def learning_mode(key):
    # This is a closed label set. Never return an operator-provided config ID.
    if key.startswith("nm-"):
        variant = key.split("-")[1]
        return {
            "a00": "surface",
            "a01": "set",
            "a02": "attention",
            "a03": "query",
            "a04": "graph",
            "a00p": "pooled",
            "a01s": "set_surface",
            "a02s": "attention_surface",
            "a03s": "query_surface",
            "a04s": "graph_surface",
            "t01": "wait",
            "t02": "timed",
            "t03": "wait_bias",
            "t04": "long_hold",
            "l01": "flanks",
            "l02": "profile",
            "v01": "value_surface",
            "noise": "geometry_noise" if key.startswith("nm-noise-s02-") else "noise",
            "clean": "continuation",
            "neighbors": "neighbors",
        }.get(
            variant,
            {
                "c": "curriculum",
                "h": "aux",
                "s": "geometry",
                "w": "horizon",
                "r": "cycles",
                "f": "features",
                "i": "imitation",
                "o": "optimization",
                "z": "combined",
            }.get(variant[0], "surface"),
        )
    if "-neighbors-" in key:
        return "neighbors_noise" if "-noise-" in key else "neighbors"
    return "noise" if "-noise-" in key else "surface"


def training_progress(db, job):
    """A completed game has unit weight even as the rollout length changes."""
    raw = db.execute(
        """
        SELECT body FROM events WHERE job=? AND kind='metric'
        AND json_extract(body, '$.stage')='epoch'
        ORDER BY seq DESC LIMIT 60
    """,
        (job,),
    )
    recent = {}
    for (body,) in raw:
        row = select(
            body,
            "decisions total_episodes errors episodes score_sum score_mean samples_s training_peak top_tier_games",
        )
        if row.get("decisions", 0) > 0:
            recent.setdefault(row["decisions"], row)
        if len(recent) == 30:
            break
    if not recent:
        return {}
    latest = recent[max(recent)]
    summary = {
        k: latest[k]
        for k in (
            "decisions",
            "total_episodes",
            "errors",
            "training_peak",
            "top_tier_games",
        )
        if k in latest
    }
    valid = [
        r
        for r in recent.values()
        if type(r.get("episodes")) is int
        and r["episodes"] > 0
        and ("score_sum" in r or "score_mean" in r)
    ]
    games = sum(r["episodes"] for r in valid)
    if games:
        score = sum(
            r["score_sum"] if "score_sum" in r else r["score_mean"] * r["episodes"]
            for r in valid
        )
        summary.update(recent_games=games, recent_score=num(score / games))
    rates = [r["samples_s"] for r in recent.values() if r.get("samples_s", 0) > 0]
    if rates:
        summary.update(samples_s=num(sum(rates) / len(rates)))
    return summary


def completed_progress(db, j):
    # Earlier jobs averaged partial games as well. Never show a partial mean
    # unless the worker provides an explicit completed count.
    row = db.execute(
        """
      SELECT body FROM events WHERE job=? AND kind='progress'
      AND json_extract(body,'$.stage')='web_rgb'
      AND json_type(body,'$.metrics.score_mean.value') IN ('integer','real')
      ORDER BY at DESC,seq DESC LIMIT 1
    """,
        (j,),
    ).fetchone()
    if not row:
        return {}
    values = select(row[0], "score_mean done errors terminal")
    count = values.get("terminal")
    if values.get("errors") == 0:
        count = values.get("done")
    if type(count) is int and 0 < count <= 100 and "score_mean" in values:
        return dict(completed=count, completed_mean=values["score_mean"])
    return {}


def snapshot(db):
    # Project from the ledger into an explicit numeric schema. No paths, IDs,
    # environment strings, logs, image URLs or free-form text cross this boundary.
    rows = db.execute("""SELECT j.id,json_extract(r.body,'$.config_id'),j.state,j.stage,j.progress,j.updated,j.reason
      FROM jobs j JOIN requests r ON j.id=r.id
      WHERE json_extract(r.body,'$.profile_id')='classic512'
         OR (json_extract(r.body,'$.profile_id')='independent64'
             AND json_extract(r.body,'$.config_id')='nm-mps-check')
      ORDER BY j.updated DESC LIMIT 256""").fetchall()
    active = []
    results = {}
    history = []
    seen = set()
    queue = 0
    chart = None
    chart_mode = None
    completed_training = []
    observed = False
    suspended = None
    for j, key, state, stage, progress, at, reason in rows:
        category = next(
            (
                k
                for k, rx in RECIPES.items()
                if isinstance(key, str) and re.fullmatch(rx, key)
            ),
            None,
        )
        if category is None:
            continue
        if state == "queued":
            queue += 1
        if not observed and state in ("succeeded", "failed", "blocked"):
            observed = True
            if state in ("failed", "blocked") and reason in (
                "warning_pressure",
                "critical_pressure",
                "safety_review_required",
                "memory_budget",
                "swap_growth",
                "low_disk",
                "telemetry_failure",
                "oom",
            ):
                suspended = {"at": num(at)}
        if (
            suspended
            and state == "failed"
            and reason == "warning_pressure"
            and abs(at - suspended["at"]) <= 15
        ):
            info = json.loads(progress or "{}")
            if category == "rgb" and info.get("unit") == "episodes":
                partial = completed_progress(db, j)
                if (
                    partial
                    and (total := num(info.get("total")))
                    and partial["completed"] <= total
                ):
                    suspended.update(partial, total=total)
            if category == "learning" and info.get("unit") == "decisions":
                done, total = num(info.get("done")), num(info.get("total"))
                if done and total and 0 < done <= total:
                    suspended.update(decisions=done, target=total)
        if state in ACTIVE and len(active) < 2:
            info = json.loads(progress or "{}")
            unit = info.get("unit")
            live = last(
                db,
                j,
                "progress",
                stage,
                "score decisions end_to_end_ms no_action score_mean errors terminal",
            )
            if category == "study_check":
                live = {}
            if category == "rgb":
                live.pop("score_mean", None)
                if stage == "web_rgb":
                    live.update(completed_progress(db, j))
                elif stage == "gt_only":
                    live["reference"] = True
                if key[-1].isdigit():
                    live["batch"] = int(key[-1])
            active.append(
                dict(
                    kind=category,
                    done=num(info.get("done")),
                    total=num(info.get("total")),
                    unit=unit if unit in UNITS else None,
                    at=num(at),
                    **live,
                )
            )
            if category == "learning":
                chart = j
                chart_mode = learning_mode(key)
        if state != "succeeded" or category not in SUMMARY:
            continue
        # Keep an actual multi-episode measurement in preference to smoke tests.
        if category in ("training", "learning") and key.endswith(("-batch", "-100")):
            continue
        if category == "film" and key.endswith("-clip"):
            continue
        if category == "rgb" and key[-1].isdigit():
            continue
        if (
            category == "learning"
            and key.endswith("-long")
            and len(completed_training) < 6
        ):
            summary = training_progress(db, j)
            # 488 complete PPO rollouts of 2,048 decisions each in the study.
            threshold = 999_424 if key.startswith("nm-") else 1_000_000
            if (
                summary.get("decisions", 0) >= threshold
                and summary.get("recent_games", 0) > 0
            ):
                completed_training.append(
                    dict(at=num(at), mode=learning_mode(key), **summary)
                )
        if key in seen and category != "rgb":
            continue
        seen.add(key)
        v = last(db, j, "metric", "result", SUMMARY[category])
        if not v:
            continue
        if category == "film" and v.get("first_decision") != 1:
            continue
        if category == "rgb" and len(history) < 8 and v.get("episodes", 0) >= 20:
            history.append(
                dict(
                    at=num(at),
                    **{
                        k: v[k]
                        for k in (
                            "score_mean",
                            "episodes",
                            "terminal",
                            "illegal",
                            "errors",
                        )
                        if k in v
                    },
                )
            )
        if category in ("actor", "random", "rgb"):
            if (
                v.get("errors") != 0
                or v.get("illegal") != 0
                or not v.get("episodes")
                or v.get("terminal") != v["episodes"]
                or "score_mean" not in v
            ):
                continue
        if category == "learning" and chart is None and v.get("decisions", 0) > 0:
            chart = j
            chart_mode = learning_mode(key)
        if category in results:
            if category in ("actor", "random", "rgb"):
                if results[category]["episodes"] >= 20 or v["episodes"] < 20:
                    continue
            elif category == "data":
                if results[category].get("windows", 0) >= v.get("windows", 0):
                    continue
            else:
                continue
        results[category] = dict(at=num(at), **v)
    return dict(
        at=int(time.time()),
        active=active,
        suspended=None if active else suspended,
        queued=queue,
        results=results,
        curve=curve(db, chart) if chart else [],
        training=training_progress(db, chart) if chart else {},
        training_mode=chart_mode,
        completed_training=completed_training,
        recent=history,
    )


def collect(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("ledger unavailable")
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.35)
    ) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        out = snapshot(db)
    return json.dumps(out, separators=(",", ":"), allow_nan=False).encode()


class Board:
    def __init__(self, path):
        self.path = path
        self.files = {
            k: ((SITE / file).read_bytes(), mime) for k, (file, mime) in FILES.items()
        }
        self.live = None

    async def refresh(self):
        while True:
            try:
                self.live = await asyncio.to_thread(collect, self.path)
            except Exception:
                self.live = None
            await asyncio.sleep(3)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await receive()
            task = asyncio.create_task(self.refresh())
            await send({"type": "lifespan.startup.complete"})
            await receive()
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await send({"type": "lifespan.shutdown.complete"})
            return
        if scope["type"] != "http":
            return await send({"type": "websocket.close", "code": 1008})
        path = scope["path"]
        host = [v.lower() for k, v in scope["headers"] if k.lower() == b"host"]
        status, body, mime = 404, b"", "text/plain"
        if host != [HOST.encode()]:
            status = 421
        elif scope["method"] not in ("GET", "HEAD"):
            status = 405
        elif scope.get("query_string") or scope.get("raw_path") != path.encode():
            status = 404
        elif path == "/live.json":
            status, body, mime = (
                (200, self.live, "application/json")
                if self.live
                else (503, b"{}", "application/json")
            )
        elif path in self.files:
            body, mime = self.files[path]
            status = 200
        headers = [
            (b"content-type", mime.encode()),
            (b"content-length", str(len(body)).encode()),
            (b"cache-control", b"private, no-store, no-transform"),
            (b"x-content-type-options", b"nosniff"),
            (b"referrer-policy", b"no-referrer"),
            (b"x-frame-options", b"DENY"),
            (b"cross-origin-resource-policy", b"same-origin"),
            (b"x-robots-tag", b"noindex, nofollow, noarchive"),
            (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
            (
                b"content-security-policy",
                b"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            ),
        ]
        await send(dict(type="http.response.start", status=status, headers=headers))
        await send(
            dict(
                type="http.response.body",
                body=body if scope["method"] != "HEAD" else b"",
            )
        )


if __name__ == "__main__":
    import uvicorn

    root = Path(os.environ["SUIKA_RUNTIME"]).resolve(strict=True)
    uvicorn.run(
        Board(root / "jobs.sqlite3"),
        host="127.0.0.1",
        port=8783,
        ws="none",
        lifespan="on",
        proxy_headers=False,
        access_log=False,
        server_header=False,
        limit_concurrency=64,
        timeout_keep_alive=5,
    )
