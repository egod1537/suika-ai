"""Immutable per-episode public observations and stochastic root targets.

Only the five public observation arrays can be read as model inputs. Targets,
episode identifiers and seeds live outside that namespace.
"""

import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.paths import ROOT, confined
from perception.data.schemas import digest, write_json

from .search import policy
from .state import CONFIG, FEATURES, SCHEMA, validate_observation

FORMAT = "search-distributions-v1"


def training_observation(ob):
    """Erase timers and pointer at the source, before any teacher record is saved."""
    row = {k: np.array(ob[k], copy=True) for k in FEATURES}
    row["danger_timer"][...] = 0
    row["global"][[-3, -1]] = 0
    if not row["action_mask"].all() or not row["global"][-2]:
        raise ValueError("hidden teacher constraints")
    return row


def partition(i):
    return "train" if i % 10 < 8 else "validation" if i % 10 == 8 else "test"


def visit_targets(stats, legal, tau):
    raw = np.asarray(stats["visits"])
    if raw.dtype.kind not in "iu" or (raw > 16384).any():
        raise ValueError("invalid visit type")
    n = raw.astype(np.int32)
    if (
        n.shape != legal.shape
        or n.sum() != stats["completed"]
        or (n[~legal] != 0).any()
        or n.min() < 0
        or not n.any()
    ):
        raise ValueError("invalid search counts")
    q = np.asarray(stats["total"], np.float64) / np.maximum(1, n)
    sq = np.asarray(stats["square"], np.float64) / np.maximum(1, n)
    mask = n > 0
    if not np.isfinite(q).all() or not np.isfinite(sq).all():
        raise ValueError("nonfinite search targets")
    return dict(
        visits=n,
        pi=policy(n, tau).astype(np.float32),
        prior=np.asarray(stats["prior"], np.float32),
        observed=mask,
        q=np.where(mask, q, 0).astype(np.float32),
        variance=np.where(mask, np.maximum(sq - q * q, 0), 0).astype(np.float32),
        relative=np.where(mask, q - q[mask].mean(), 0).astype(np.float32),
    )


class Episode:
    def __init__(self, p, options):
        self.p = p
        self.options = options
        self.rows = []

    def append(self, ob, stats, a, before, reward, term, trunc):
        validate_observation(ob, self.p)
        targets = visit_targets(stats, ob["action_mask"], self.options["tau"])
        if (
            not 0 <= a < self.p.actions
            or not targets["observed"][a]
            or not ob["action_mask"][a]
        ):
            raise ValueError("unvisited decision")
        self.rows.append(
            dict(
                **{k: np.array(ob[k], copy=True) for k in FEATURES},
                **targets,
                selected=np.int32(a),
                score=np.int32(before),
                reward=np.int32(reward),
                terminal=bool(term),
                truncated=bool(trunc),
            )
        )

    def seal(self, directory, result):
        if result["error"] or not self.rows:
            return None
        data = {k: np.stack([a[k] for a in self.rows]) for k in self.rows[0]}
        length = len(self.rows)
        success = result["terminal"] and not result["truncated"]
        data.update(
            step=np.arange(length, dtype=np.int32),
            remaining_return=(result["score"] - data["score"]).astype(np.float32),
            return_valid=np.full(length, success, dtype=bool),
        )
        if not success:
            data["remaining_return"].fill(0)  # masked placeholder
        validate(data, self.p)
        if (
            bool(data["terminal"][-1]) != result["terminal"]
            or bool(data["truncated"][-1]) != result["truncated"]
            or int(data["reward"].sum()) != result["score"]
        ):
            raise ValueError("episode result")
        idx = result["episode"]
        name = f"shards/{idx:06d}.npz"
        path = confined(directory, name)
        if path.exists() and (directory / "episodes" / f"{idx}.json").exists():
            raise FileExistsError("episode already sealed")
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez_compressed(f, **data)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        os.replace(tmp, path)
        return dict(
            episode=idx,
            split=partition(idx),
            seed=result["seed"],
            length=length,
            score=result["score"],
            terminal=result["terminal"],
            truncated=result["truncated"],
            reason=result["reason"],
            path=name,
            sha256=digest(path),
            bytes=path.stat().st_size,
        )


def validate(data, p):
    n = len(data["step"])
    expected = {
        "objects": (n, p.cap, 4 + p.K),
        "object_mask": (n, p.cap),
        "global": (n, 2 * p.S + 3),
        "danger_timer": (n,),
    }
    expected.update(
        {
            k: (n, p.actions)
            for k in (
                "action_mask",
                "observed",
                "pi",
                "visits",
                "prior",
                "q",
                "variance",
                "relative",
            )
        }
    )
    expected.update(
        {
            k: (n,)
            for k in (
                "step",
                "selected",
                "reward",
                "terminal",
                "truncated",
                "score",
                "remaining_return",
                "return_valid",
            )
        }
    )
    if not 1 <= n <= p.max_turns or set(data) != set(expected):
        raise ValueError("invalid search columns")
    for key, shape in expected.items():
        x = data[key]
        if x.shape != shape or x.dtype.kind not in "iufb" or not np.isfinite(x).all():
            raise ValueError("invalid column " + key)
    for key in (
        "object_mask",
        "action_mask",
        "observed",
        "terminal",
        "truncated",
        "return_valid",
    ):
        if data[key].dtype != np.bool_:
            raise ValueError("expected boolean mask")
    if any(
        data[k].dtype.kind not in "iu"
        for k in ("step", "visits", "selected", "reward", "score")
    ):
        raise ValueError("inexact categorical values")
    mask = data["action_mask"]
    pi = data["pi"]
    seen = data["observed"]
    idx = data["selected"]
    if (
        (data["prior"] < 0).any()
        or idx.min() < 0
        or idx.max() >= p.actions
        or not seen[np.arange(n), idx].all()
        or not mask.any(1).all()
        or not np.array_equal(seen, data["visits"] > 0)
        or data["visits"].min() < 0
        or seen[~mask].any()
        or (pi[~seen] != 0).any()
        or (pi < 0).any()
        or not np.allclose(pi.sum(1), 1.0, atol=1.0e-6)
        or (data["variance"] < 0).any()
        or (data["prior"][~mask] != 0).any()
        or not np.allclose(data["prior"].sum(1), 1.0, atol=1.0e-5)
    ):
        raise ValueError("invalid root targets")
    terminal = data["terminal"]
    cut = data["truncated"]
    returns = data["remaining_return"]
    if (
        not np.array_equal(data["step"], np.arange(n))
        or terminal[:-1].any()
        or cut[:-1].any()
        or not (terminal[-1] or cut[-1])
        or (terminal & cut).any()
        or data["score"][0] != 0
        or not np.array_equal(data["score"][1:], np.cumsum(data["reward"])[:-1])
        or (data["return_valid"] != bool(terminal[-1])).any()
        or (
            terminal[-1]
            and not np.array_equal(returns, np.cumsum(data["reward"][::-1])[::-1])
        )
    ):
        raise ValueError("invalid return boundary")


def checked_path(root, item):
    if item["path"] != f"shards/{item['episode']:06d}.npz":
        raise ValueError("invalid shard ID")
    path = confined(root, item["path"])
    if (
        not (path.stat().st_size == item["bytes"] <= 64 * 1024**2)
        or digest(path) != item["sha256"]
    ):
        raise ValueError("shard checksum")
    return path


def seal(c, p, ordered):
    shards = []
    counts = Counter()
    offsets = Counter()
    size = 0
    active = "complete" if (ROOT / "build/complete/built.json").is_file() else "core"
    seen = set()
    for row in ordered:
        if c.stopping():
            raise InterruptedError
        item = row.get("shard")
        if item is None:
            if not row["error"]:
                raise ValueError("missing episode")
            continue
        index = row["episode"]
        if (
            item["episode"] != index
            or item["split"] != partition(index)
            or item["seed"] in seen
        ):
            raise ValueError("inconsistent teacher group")
        seen.add(item["seed"])
        checked_path(c.path, item)
        split = item["split"]
        size += item["bytes"]
        if size > c.req.resources.estimated_disk_bytes:
            raise RuntimeError("low_disk")
        counts[split] += 1
        shards.append(item | dict(offset=offsets[split]))
        offsets[split] += item["length"]
        c.progress("sealing", index + 1, len(ordered), "episodes")
    if not all(counts[s] for s in ("train", "validation", "test")):
        raise ValueError("empty episode partition")
    obj = dict(
        format=FORMAT,
        schema=SCHEMA,
        profile=c.req.profile_id,
        config_hash=p.config_hash,
        git=c.req.git_commit,
        recipe_hash=c.req.config_hash,
        build=digest(ROOT / "build" / active / "built.json"),
        teacher=c.options.get("variant", "pure-uct"),
        teacher_version=digest(c.input("checkpoint"))
        if c.req.checkpoint_id
        else c.req.git_commit,
        base_seed=c.req.seed,
        search=c.options,
        fields=list(FEATURES),
        root_group=["episode", "step"],
        splits=dict(counts),
        decisions=dict(offsets),
        bytes=size,
        shards=shards,
    )
    file = c.path / "teacher.json"
    write_json(file, obj)
    c.output("search-dataset", file.name)
    return dict(
        shard_bytes=size,
        train_decisions=offsets["train"],
        val_decisions=offsets["validation"],
        test_decisions=offsets["test"],
        train_episodes=counts["train"],
        dataset_sha256=digest(file),
    )


class SearchDataset:
    def __init__(self, path, p, split, *, classic_study=False):
        if split not in ("train", "validation", "test"):
            raise ValueError("unknown partition")
        self.p = p
        self.root = path.parent
        self.hash = digest(path)
        m = self.manifest = json.loads(path.read_bytes())
        self.classic_study = classic_study
        config = CONFIG
        if classic_study:
            from experiment_runtime.studies import CLASSIC

            from .state import seed_for

            config = CLASSIC
            study = m["search"]["study"]
            if (
                m["profile"] != "classic512"
                or study["experiment"]["kind"] != "teacher"
                or study["experiment"]["split"] != "teacher"
                or m["base_seed"] != study["seeds"]["teacher"]
            ):
                raise ValueError("not an independent Classic teacher")
        if (
            m["format"] != FORMAT
            or m["schema"] != SCHEMA
            or m["config_hash"] != p.config_hash
            or p.config_hash != digest(config)
            or m["fields"] != list(FEATURES)
        ):
            raise ValueError("incompatible teacher manifest")
        offsets = Counter()
        seeds, ids = set(), set()
        for a in m["shards"]:
            if (
                partition(a["episode"]) != a["split"]
                or (
                    classic_study
                    and a["seed"]
                    != seed_for("nm-game", "teacher", m["base_seed"], a["episode"])
                )
                or a["episode"] in ids
                or a["seed"] in seeds
                or a["offset"] != offsets[a["split"]]
                or not 0 < a["length"] <= p.max_turns
            ):
                raise ValueError("duplicate/overlapping episode groups")
            ids.add(a["episode"])
            seeds.add(a["seed"])
            offsets[a["split"]] += a["length"]
        self.items = [a for a in m["shards"] if a["split"] == split]
        self.length = offsets[split]
        if (
            dict(offsets) != m["decisions"]
            or not self.items
            or len(self.items) != m["splits"][split]
        ):
            raise ValueError("shard offset table")

    def load(self, i):
        item = self.items[i]
        p = checked_path(self.root, item)
        with np.load(p, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        validate(data, self.p)
        if self.classic_study and (
            data["danger_timer"].any()
            or data["global"][:, [-3, -1]].any()
            or not data["action_mask"].all()
            or not data["global"][:, -2].all()
        ):
            raise ValueError("unexpected teacher inputs")
        if (
            len(data["step"]) != item["length"]
            or bool(data["terminal"][-1]) != item["terminal"]
            or bool(data["truncated"][-1]) != item["truncated"]
            or int(data["reward"].sum()) != item["score"]
        ):
            raise ValueError("episode manifest disagreement")
        return data
