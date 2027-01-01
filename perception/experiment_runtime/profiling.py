"""Short fixed-work experiments. Keep cProfile dumps and stack paths private."""

import cProfile
import csv
import hashlib
import pstats
import re
import statistics
import time
from pathlib import Path

from perception.data.schemas import write_json

from .contracts import utc


def trace(c):
    from planning.jobs import fixed

    reps, batch = c.options["reps"], c.options["batch"]
    prof = cProfile.Profile()
    start = time.perf_counter()
    stamps, signatures = [], {}
    capture = c.options["instrument"]
    passes = (1 + int(capture)) * reps
    for r in range(reps):
        for enabled in (
            ((True, False) if r % 2 else (False, True)) if capture else (False,)
        ):
            ticks = 0
            hashes = []
            phase = "instrumented" if enabled else "control"
            t = time.perf_counter()
            if enabled:
                prof.enable()
            try:
                for i in range(batch):
                    if i % 8 == 0:
                        if c.stopping():
                            raise InterruptedError
                        c.progress(
                            phase,
                            len(stamps) * batch + i,
                            passes * batch,
                            "episodes",
                            ticks=ticks,
                            decisions=i * 14,
                        )
                    state, delta = fixed((r * batch + i, c.req.seed))
                    hashes.append(state)
                    ticks += delta
            finally:
                prof.disable()
            elapsed = time.perf_counter() - t
            sig = hashlib.sha256(str((ticks, hashes)).encode()).hexdigest()
            if sig != signatures.setdefault(r, sig):
                raise ValueError("profile influenced physics")
            stamps.append(
                dict(
                    phase=phase,
                    rep=r,
                    at=t - start,
                    seconds=elapsed,
                    ticks=ticks,
                    ticks_s=ticks / elapsed,
                )
            )

    rows = []
    if capture:
        stats = pstats.Stats(prof)
        for (src, line, func), (_, calls, own, cumulative, _) in sorted(
            stats.stats.items(), key=lambda p: -p[1][3]
        )[:80]:
            # Do not store arguments, stack locals, command lines, addresses or absolute paths.
            name = re.sub(r"[^a-zA-Z0-9_.]", "_", Path(src).name)[:50]
            fn = re.sub(r"[^a-zA-Z0-9_.]", "_", re.sub("0x[0-9a-fA-F]+", "", func))[:90]
            rows.append(
                dict(
                    source=name,
                    line=line,
                    function=fn,
                    calls=calls,
                    self_ms=1000 * own,
                    inclusive_ms=1000 * cumulative,
                )
            )
    meta = dict(
        run_id=c.req.job_id, created_utc=utc(), git=c.req.git_commit, seed=c.req.seed
    )
    write_json(
        c.path / "profile.json",
        dict(**meta, phases=stamps, functions=rows, signatures=signatures),
    )
    c.output("profile", "profile.json", True)
    with (c.path / "profile.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=[*meta, *stamps[0]])
        writer.writeheader()
        writer.writerows(meta | stamp for stamp in stamps)
    c.output("profile-csv", "profile.csv", True)
    plain = [v for v in stamps if v["phase"] == "control"]
    ticks = sum(r["ticks"] for r in plain)
    wall = sum(r["seconds"] for r in plain)
    overhead = None
    if capture:
        ratios = [
            stamps[i + 1]["seconds"] / stamps[i]["seconds"]
            if stamps[i]["phase"] == "control"
            else stamps[i]["seconds"] / stamps[i + 1]["seconds"]
            for i in range(0, len(stamps), 2)
        ]
        overhead = statistics.median(ratios) - 1
    return dict(
        physics_ticks_s=ticks / wall,
        decisions_s=14 * reps * batch / wall,
        seconds=wall,
        physics_ticks=ticks,
        ticks_s_median=statistics.median(r["ticks_s"] for r in plain),
        profile_overhead=overhead,
        instrumented=capture,
        checksums_equal=True,
        episodes=reps * batch,
    )
