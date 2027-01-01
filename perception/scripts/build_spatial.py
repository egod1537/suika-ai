"""Build the optional, CPU-only public-observation evaluator in place."""

import os
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import Distribution


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    ext = Pybind11Extension(
        "planning.spatial._kernel",
        ["planning/spatial/_kernel.cpp"],
        cxx_std=17,
        extra_compile_args=["/O2", "/fp:precise"]
        if os.name == "nt"
        else ["-O3", "-ffp-contract=off"],
    )
    distribution = Distribution(
        {"name": "spatial", "ext_modules": [ext], "packages": ["planning.spatial"]}
    )
    cmd = build_ext(distribution)
    cmd.inplace = True
    cmd.force = True
    cmd.ensure_finalized()
    cmd.run()
    print(cmd.get_ext_fullpath(ext.name))


if __name__ == "__main__":
    main()
