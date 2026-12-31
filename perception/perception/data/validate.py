"""Validate immutable screen datasets without importing the simulator or torch."""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from ..adapters.display import RENDERER
from ..contracts import SIM_SCHEMA, WEB_RENDERER, Label, Profile
from .provider_simulator import capture_policy, episode_seed
from .regions import UI_SIZE, pixels
from .schemas import digest
from .shards import fingerprint, paths, read_array
from .transforms import Geometry


def tasks(
    windows, per_episode, seed, *, test_only=False, decision_only=False, replays=None
):
    if replays is not None:
        from .rare import replay_tasks

        if test_only or decision_only:
            raise ValueError("conflicting replay cohort")
        return replay_tasks(replays, per_episode, windows)
    if (
        type(test_only) is not bool
        or type(decision_only) is not bool
        or test_only
        and decision_only
    ):
        raise ValueError("invalid holdout partition")
    if windows < 1 or not 1 <= per_episode <= 100:
        raise ValueError("invalid window or episode bounds")
    # Permute whole blocks independently. Growing a dataset never moves an old
    # seed from a holdout into training. No restores or branches cross episodes.
    result = []
    for index in range(math.ceil(windows / per_episode)):
        if index % 10 == 0:
            order = sorted(
                range(index, index + 10), key=lambda i: episode_seed(seed, i)
            )
            assignment = dict(zip(order, ["train"] * 8 + ["val", "test"], strict=True))
        result.append(
            {
                "episode_id": f"ep{index:07d}",
                "index": index,
                "seed": episode_seed(seed, index),
                "split": "test"
                if test_only
                else "val"
                if decision_only
                else assignment[index],
                "windows": min(per_episode, windows - index * per_episode),
            }
        )
    return result


def checked(root, manifest, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or digest(path) != manifest[
        "checksums"
    ].get(name):
        raise ValueError(f"dataset checksum mismatch: {name}")
    return path


def read_manifest(root, building=False):
    root = Path(root)
    path = root / "manifest.json"
    if not building and digest(path) != (root / "SEALED").read_text().strip():
        raise ValueError("dataset seal mismatch")
    m = json.loads(path.read_bytes())
    p = Profile(**m["profile"])
    geometry = Geometry(p, tuple(m["board_size"]))
    if (
        m["schema"] != SIM_SCHEMA
        or p.schema != SIM_SCHEMA
        or (m["source"], m["renderer_version"])
        not in (("synthetic", RENDERER), ("web", WEB_RENDERER))
        or (m["source"] == "web") != p.profile_id.startswith(WEB_RENDERER + "-")
        or (
            "actor_sha256" in m
            and (
                m["source"] != "web"
                or not isinstance(m["actor_sha256"], str)
                or not re.fullmatch("[a-f0-9]{64}", m["actor_sha256"])
            )
        )
        or (
            "test_only" in m
            and (
                m["test_only"] is not True
                or m["source"] != "web"
                or m["splits"] != {"train": 0, "val": 0, "test": m["windows"]}
            )
        )
        or (
            "decision_only" in m
            and (
                m["decision_only"] is not True
                or m["source"] != "web"
                or "actor_sha256" not in m
                or m["splits"] != {"train": 0, "val": m["windows"], "test": 0}
            )
        )
        or (
            "replays" in m
            and (
                m["source"] != "web"
                or "test_only" in m
                or "decision_only" in m
                or "actor_sha256" in m
                or not m["replays"]
            )
        )
        or m["config_hash"] != p.config_hash
        or m["box"] != list(geometry.box)
        or m["ui_size"] != list(UI_SIZE)
        or m["image_to_world"] != [list(v) for v in p.image_to_world()]
        or m["stride"] != math.ceil(p.hz / 30)
        or m["storage"] not in ("npz", "mmap")
        or not m["commit"]
        or m["identity"]
        != fingerprint(
            {
                k: v
                for k, v in m.items()
                if k not in ("checksums", "identity", "frames", "episodes", "splits")
            }
        )
    ):
        raise ValueError("incompatible dataset metadata")
    return m, geometry


def check_ui(ui, p):
    keys = {
        "current_type",
        "next_type",
        "score",
        "drop_x",
        "can_drop",
        "gameplay_state",
        "cooldown_seconds",
        "danger_ratio",
    }
    if set(ui) != keys | {"valid"} or ui["valid"] != {
        k: ui[k] is not None for k in keys
    }:
        raise ValueError("inconsistent UI validity")
    if any(
        ui[k] is not None and ui[k] not in range(p.spawnable)
        for k in ("current_type", "next_type")
    ):
        raise ValueError("invalid type")
    if (
        type(ui["score"]) is not int
        or not 0 <= ui["score"] < 1000000
        or type(ui["can_drop"]) is not bool
        or not 0 <= ui["drop_x"] <= 1
        or ui["gameplay_state"] not in ("playing", "game_over")
        or ui["cooldown_seconds"] is not None
        or ui["danger_ratio"] is not None
    ):
        raise ValueError("invalid or private UI data")


def check_labels(labels, ep, p, stride, coverage, classes, collisions):
    ticks = ep["ticks"]
    n = len(ticks)
    starts = ep["starts"]
    if (
        len(labels) != n
        or ep["frames"] != n
        or len(starts) != ep["windows"]
        or starts != sorted(set(starts))
        or any(i < 0 or i + 3 >= n for i in starts)
        or {j for i in starts for j in range(i, i + 4)} != set(range(n))
    ):
        raise ValueError("missing or repeated frames/windows")
    if any(b <= a for a, b in zip(ticks, ticks[1:])) or any(
        ticks[i + j] != ticks[i] + stride * j for i in starts for j in range(4)
    ):
        raise ValueError("invalid or duplicate tick sequence")
    geometries = [Geometry(p, (w, w * 3 // 2)) for w in (128, 256, 384)]
    for i, m in enumerate(labels):
        t = ticks[i]
        if (
            set(m)
            != {
                "tick",
                "label_tick",
                "timestamp",
                "frame_index",
                "objects",
                "ui",
                "provenance",
            }
            or m["frame_index"] != i
            or type(t) is not int
            or t < 0
            or m["tick"] != t
            or m["label_tick"] != t
            or not math.isclose(m["timestamp"], t / p.hz, abs_tol=1e-9)
        ):
            raise ValueError("invalid timestamp or label clock")
        ui = m["ui"]
        check_ui(ui, p)
        if ui["gameplay_state"] == "game_over" and i != n - 1:
            raise ValueError("terminal boundary crossed")
        tags = m["provenance"]
        if set(tags) != {
            "turn",
            "merge_count",
            "phase",
            "near_terminal",
            "pre_merge",
            "post_merge",
        } or tags["phase"] not in ("early", "mid", "late"):
            raise ValueError("invalid provenance")
        coverage[tags["phase"]] += 1
        for key in ("near_terminal", "pre_merge", "post_merge"):
            coverage[key] += int(tags[key])
        coverage["terminal"] += int(ui["gameplay_state"] == "game_over")
        coverage["can_drop"] += int(ui["can_drop"])
        obs = m["objects"]
        coverage["empty"] += int(not obs)
        coverage["dense"] += int(len(obs) >= 20)
        if len(obs) > p.max_objects:
            raise ValueError("object overflow")
        last = -1
        seen = [set() for g in geometries]
        for row in obs:
            o = Label(**row)
            if (
                o.entity_id <= last
                or o.type_id not in p.type_ids
                or o.angle is not None
                or o.omega is not None
                or o.has_contacted is not None
                or not all(
                    v is not None and math.isfinite(v)
                    for v in (o.x, o.y, o.radius, o.vx, o.vy)
                )
                or o.radius != p.radii[o.type_id]
                or not 0 <= o.visible_fraction <= 1
                or o.regression_valid
                != (
                    o.visible_fraction >= 0.5
                    and 0 <= o.x < p.width
                    and 0 < o.y <= p.height
                )
            ):
                raise ValueError("invalid GT, visibility or object identity")
            last = o.entity_id
            classes[o.type_id] += 1
            coverage["occluded_objects"] += int(o.visible_fraction < 0.90)
            coverage["invisible_objects"] += int(o.visible_fraction == 0)
            coverage["small_objects"] += int(o.radius <= p.width * 0.05)
            coverage[
                "static_objects" if math.hypot(o.vx, o.vy) < 0.1 else "moving_objects"
            ] += 1
            if o.visible_fraction > 0:
                for cells, g in zip(seen, geometries, strict=True):
                    cell = tuple(int(v // 4) for v in g.project(o.x, o.y))
                    collisions[str(g.size[0])] += int(cell in cells)
                    cells.add(cell)


def validate(root, building=False):
    root = Path(root)
    m, g = read_manifest(root, building)
    p = g.profile

    def load(name):
        return checked(root, m, name)

    expected = tasks(
        m["windows"],
        m["windows_per_episode"],
        m["seed"],
        test_only=m.get("test_only", False),
        decision_only=m.get("decision_only", False),
        replays=m.get("replays"),
    )
    eps = [json.loads(s) for s in load("episodes.jsonl").read_bytes().splitlines()]
    if len(eps) != m["episodes"] or len(eps) != len(expected):
        raise ValueError("missing episode")
    if len({e["seed"] for e in eps}) != len(eps) or len(
        {e["episode_id"] for e in eps}
    ) != len(eps):
        raise ValueError("duplicate seed or episode")
    required = {"episodes.jsonl"}
    splits = {}
    for split in ("train", "val", "test"):
        name = f"splits/{split}.json"
        required.add(name)
        ids = json.loads(load(name).read_bytes())
        if ids != [t["episode_id"] for t in expected if t["split"] == split]:
            raise ValueError("leaked or missing split members")
        splits[split] = sum(e["windows"] for e in eps if e["split"] == split)
    if splits != m["splits"]:
        raise ValueError("split mismatch")
    coverage, classes, collisions, policies = Counter(), Counter(), Counter(), Counter()
    for task, ep in zip(expected, eps, strict=True):
        if (
            any(ep[k] != v for k, v in task.items())
            or ep["config_hash"] != p.config_hash
        ):
            raise ValueError("episode identity mismatch")
        if ep["policy"] != (
            "training_replay"
            if "replays" in m
            else capture_policy(ep["seed"], mixed="actor_sha256" in m)
        ):
            raise ValueError("policy mismatch")
        if m.get("decision_only") or m.get("replays"):
            if (
                ep["starts"] != list(range(0, ep["windows"] * 4, 4))
                or ep["frames"] != 4 * ep["windows"]
            ):
                raise ValueError("overlapping decision windows")
        policies[ep["policy"]] += 1
        name, meta = paths(ep, m["storage"])
        required.update([name, meta])
        if ep["shards"] != [[name, ep["frames"]]] or ep["labels"] != meta:
            raise ValueError("unexpected shard names")
        a = read_array(load(name), m["storage"])
        if (
            a.dtype != np.uint8
            or a.shape != (ep["frames"], pixels(g), 3)
            or not a.flags.c_contiguous
        ):
            raise ValueError("invalid RGB array")
        if np.any(np.ptp(a[:, -4 * UI_SIZE[0] * UI_SIZE[1] :: 64, 0], axis=1) < 3):
            raise ValueError("blank observation")
        del a
        check_labels(
            json.loads(load(meta).read_bytes()),
            ep,
            p,
            m["stride"],
            coverage,
            classes,
            collisions,
        )
    if required != set(m["checksums"]) or sum(e["frames"] for e in eps) != m["frames"]:
        raise ValueError("missing or duplicate data file")
    return {
        "hash": digest(root / "manifest.json"),
        "episodes": len(eps),
        "windows": m["windows"],
        "frames": m["frames"],
        "splits": splits,
        "coverage": coverage,
        "classes": classes,
        "policies": policies,
        "collisions": collisions,
        "smallest_diameter": {
            str(w): 2 * min(p.radii) * Geometry(p, (w, w * 3 // 2)).box[2] / p.width
            for w in (128, 256, 384)
        },
        "bytes": sum(
            (root / name).stat().st_size for name in required | {"manifest.json"}
        ),
    }
