"""A fixed resolution experiment. Keep every seed independent of the PPO test."""

import json
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import CLASSIC, FOLDER
from perception.data.schemas import digest
from planning.long_horizon.protocol import panel, read_protocol
from planning.state import Profile, seed_for

ROOT = Path(__file__).resolve().parents[2]
PLAN = FOLDER / "grid41.json"
PROFILE = FOLDER / "classic41.json"
NATIVE = ROOT / "scripts" / "grid41"
DATA = ROOT / "runtime" / "spatial" / "grid41"
PUBLIC = ROOT.parent / "docs/research/v01"
BINS = 41
HOLD = 28
LIMIT = 200000
CAP = {2: 71, 4: 266}
NEAREST = tuple((511 * i + 20) // 40 for i in range(BINS))


def read(path):
    return json.loads(path.read_bytes())


def plan():
    p = read(PLAN)
    if (
        p["id"] != "classic-grid41-v1"
        or p["scheduler_enabled"]
        or p["panels"] != {"train": 384, "validation": 48, "test": 128}
        or p["seed_domain"] != "grid41-play-v1"
        or [q["s"] for q in p["init"]] != [101041, 101073, 101097]
        or p["profile"]
        != {"bins": BINS, "hold": HOLD, "hz": 50, "limit": LIMIT, "spawn": 5}
        or [
            p["search"][k]
            for k in (
                "full_first",
                "distinct_live",
                "next",
                "third_per_kind",
                "fourth_per_kind",
                "max_two",
                "max_four",
                "later_weights",
            )
        ]
        != [41, 3, 10, 3, 2, 71, 266, [0.85, 0.70, 0.70]]
        or read(PROFILE) != read(CLASSIC) | {"action_bins": BINS}
    ):
        raise ValueError("changed Classic grid or study plan")
    return p


def sources():
    paths = [
        PLAN,
        PROFILE,
        CLASSIC,
        Path(__file__),
        Path(__file__).with_name("collect.py"),
        ROOT / "planning/spatial/selected.py",
        NATIVE / "main.cpp",
        NATIVE / "forecast.hpp",
        NATIVE / "CMakeLists.txt",
    ]
    return {
        f.relative_to(ROOT).as_posix(): digest_obj(f.read_text(encoding="utf8"))
        for f in paths
    }


def allocation():
    p = plan()
    groups = {
        tag: [seed_for(p["seed_domain"] + "-" + tag, i) for i in range(n)]
        for tag, n in p["panels"].items()
    }
    flat = [s for g in groups.values() for s in g]
    old = read_protocol()
    excluded = {41882, 103, 900}
    for tag, n in (
        ("val", 1),
        ("test", 1),
        ("stage", 4),
        ("confirmation", 2),
        ("sensor", 1),
    ):
        for i in range(n):
            excluded.update(panel(old, tag, replicate=i))
    for name in ("next_ties", "one_step_confirm", "vx03_followup"):
        cfg = read(FOLDER / (name + ".json"))
        excluded.update(seed_for(cfg["seed_domain"], i) for i in range(cfg["games"]))
    if (
        len(set(flat)) != len(flat)
        or excluded.intersection(flat)
        or min(flat) < 1_000_000
    ):
        raise ValueError("overlapping evaluation streams")
    return groups


def world(bins=BINS):
    from merge_sim import Simulator

    if bins not in (BINS, 512):
        raise ValueError("unsupported resolution")
    file = CLASSIC if bins == 512 else PROFILE
    env = Simulator(str(file))
    p = Profile.of(env, file, classic=True)
    if (
        p.actions != bins
        or p.hz != 50
        or p.S != 5
        or p.K != 11
        or p.spawn != (0.2,) * 5
    ):
        raise ValueError("incompatible Classic schema")
    return env, p


def grid(env, n=BINS):
    x = np.array([env.action_position(i) for i in range(n)])
    np.testing.assert_allclose(x, np.linspace(0.444, 5.604, n), atol=1e-6, rtol=0)
    return x


def identity(executable):
    path = Path(executable).resolve(strict=True)
    return digest_obj(
        {"code": sources(), "engine": digest(path), "assignment": allocation()}
    )
