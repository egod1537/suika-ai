"""Python interface for the C++ merge simulator."""

from pathlib import Path

from . import _core
from ._core import BatchSimulator, Simulator, Snapshot, build_info

_default_config = Path(_core.__file__).resolve().with_name("default.json")

__all__ = ["BatchSimulator", "Simulator", "Snapshot", "build_info"]
