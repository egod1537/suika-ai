"""Compatibility command for comparing Classic against original PNGs."""

from pathlib import Path
import sys


source = (Path(__file__).resolve().parent / "../../python").resolve()
if (source / "classic_benchmark").is_dir():
    sys.path.insert(0, str(source))

from classic_benchmark.__main__ import main
from classic_benchmark.capture import browser_binary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", type=Path, default=Path(__file__).with_name("classic-scenes.json"))
    options, rest = parser.parse_known_args()
    sys.exit(main(["capture", str(options.scenes), str(options.output),
                   "--references", str(options.references), *rest]))
