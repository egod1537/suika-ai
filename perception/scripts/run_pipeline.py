"""Bounded desktop sweeps. Always verify the same bytes across worker counts."""

import argparse
import json
import statistics
from pathlib import Path

import yaml

from perception.data.parallel import generate_parallel
from perception.data.shards import atomic_json

COUNTS = (1, 2, 4, 6, 8)


def sweep(settings, folder, windows, rounds):
    if not 1 <= rounds <= 5 or not 200 <= windows <= 2000:
        raise ValueError("sweep requires 1..5 rounds of 200..2000 windows")
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for r in range(rounds):
        expected = None
        for n in COUNTS if r % 2 == 0 else reversed(COUNTS):
            cfg = settings | dict(
                seed=830018 + r, out=str(folder / f"round{r}-workers{n}")
            )
            result = generate_parallel(cfg, windows, n)
            if expected and expected != result["hash"]:
                raise RuntimeError("scheduler changed output bytes")
            expected = result["hash"]
            rows.append(result | dict(trial=r))
            atomic_json(folder / "progress.json", rows)
            print(
                json.dumps(
                    {
                        k: result[k]
                        for k in ("workers", "windows_s", "peak_rss", "failures")
                    }
                ),
                flush=True,
            )
    summaries = []
    selected = None
    for n in COUNTS:
        subset = [r for r in rows if r["workers"] == n]
        report = {
            k: statistics.median([r[k] for r in subset])
            for k in (
                "episodes_s",
                "frames_s",
                "windows_s",
                "bytes_window",
                "cpu_percent",
                "seconds",
                "seal_seconds",
            )
        }
        for k in ("render", "gt", "preprocess", "writer_wait", "write"):
            report[k + "_ms_frame"] = statistics.median(
                r["timings"][k] * 1000 / r["frames"] for r in subset
            )
        speedup = report["windows_s"] / summaries[0]["windows_s"] if summaries else 1.0
        report.update(
            workers=n,
            speedup=speedup,
            efficiency=speedup / n,
            peak_rss=max(r["peak_rss"] for r in subset),
            failures=sum(r["failures"] for r in subset),
            peak_waiting=max(r["peak_waiting"] for r in subset),
            peak_writing=max(r["peak_writing"] for r in subset),
            poll_max_ms=max(r["poll_max_ms"] for r in subset),
        )
        summaries.append(report)
        if (
            report["failures"]
            or report["cpu_percent"] > 90
            or report["poll_max_ms"] > 500
        ):
            continue
        if selected is None or report["windows_s"] > selected["windows_s"] * 1.05:
            selected = report
    if selected is None:
        raise RuntimeError("no safe configuration")
    stats = dict(
        selected=selected["workers"],
        rounds=rounds,
        windows=windows,
        rows=summaries,
        temperature="unavailable",
        hashes=sorted(set(r["hash"] for r in rows)),
    )
    atomic_json(folder / "sweep.json", stats)
    print(json.dumps(stats))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("sweep", "collect"))
    p.add_argument("--config", default="configs/dataset_actual.yaml")
    p.add_argument("--windows", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--sweep", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    settings = yaml.safe_load(Path(args.config).read_bytes())
    if args.action == "sweep":
        sweep(settings, args.out, args.windows, args.rounds)
    else:
        if not args.sweep:
            p.error("collect requires --sweep pointing to a completed sweep.json")
        n = json.loads(args.sweep.read_bytes())["selected"]
        print(
            json.dumps(
                generate_parallel(
                    settings | {"out": str(args.out)}, args.windows, n, args.resume
                )
            )
        )


if __name__ == "__main__":
    main()
