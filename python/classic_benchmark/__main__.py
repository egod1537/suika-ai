"""Command-line access to the Classic benchmark API."""

import argparse
from pathlib import Path
import sys

from . import capture_suite, compare_reports


def progress(row):
    percent = row.get("exact_percent")
    result = f"{percent:.5f}%" if percent is not None else "captured"
    print(f"{row['case']}  {row['frame']:16}  {result}  score {row['score']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Replay a suite on a running local server")
    capture.add_argument("scenes", type=Path)
    capture.add_argument("output", type=Path)
    capture.add_argument("--references", type=Path, help="Local folder of Steam PNGs")
    capture.add_argument("--baseline", type=Path, help="Compare with a previous capture after playback")
    capture.add_argument("--port", type=int, default=8781)
    capture.add_argument("--raster", choices=("canvas", "webgl"), default="canvas")
    capture.add_argument("--profile", choices=("mesa", "windows"), default="mesa")
    capture.add_argument("--quiet", action="store_true", help="Print the summary without per-frame progress")
    compare = commands.add_parser("compare", help="Compare two captured runs without a browser")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("output", type=Path)
    for command in (capture, compare):
        command.add_argument("--max-original-loss-pp", type=float, help="Fail on a larger per-frame loss vs Steam")
        command.add_argument("--max-web-change-pp", type=float, help="Fail when more of a frame changes vs baseline")
    options = parser.parse_args(argv)
    policy = dict(max_original_loss_pp=options.max_original_loss_pp, max_web_change_pp=options.max_web_change_pp)
    try:
        if options.command == "capture":
            if not options.baseline and any(value is not None for value in policy.values()):
                parser.error("Regression thresholds on capture require --baseline")
            result = capture_suite(options.scenes, options.output, references=options.references,
                                   port=options.port, raster=options.raster, profile=options.profile,
                                   on_frame=None if options.quiet else progress)
            print(f"Captured {result['frames']}/{result['expected_frames']} frames: {options.output / 'metrics.json'}")
            if result["minimum_exact_percent"] is not None:
                print(f"Original: {result['passed']}/{result['reference_frames']} passed 99%; "
                      f"minimum {result['minimum_exact_percent']:.5f}%")
            for error in result["errors"]:
                print(f"{error['case'] or 'Browser'}: {error['message']}", file=sys.stderr)
            if not options.baseline:
                return 2 if result["errors"] else int(not result["ok"])
            candidate, output = options.output, options.output / "comparison"
        else:
            candidate, output = options.candidate, options.output
        result = compare_reports(options.baseline, candidate, output, **policy)
        print(f"{result['changed_frames']}/{result['frames']} frames changed; "
              f"{result['failed_frames']} failed: {output / 'index.html'}")
        if result["worst_original_delta_pp"] is not None:
            print(f"Worst change vs original: {result['worst_original_delta_pp']:+.5f} pp")
        return 2 if result["errors"] else int(not result["ok"])
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"Classic benchmark: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
