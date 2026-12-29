import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..contracts import SCHEMA
from .schemas import digest, write_json
from .split import split_episodes


def generate(provider, out, windows, frames_per_episode=19, shard_frames=8):
    if windows < 1 or frames_per_episode < 4 or not 1 <= shard_frames <= 32:
        raise ValueError("invalid generation limits")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=out.parent, prefix=".building-"))
    episodes, checksums = [], {}
    remaining = windows
    try:
        (stage / "shards").mkdir()
        (stage / "splits").mkdir()
        for sequence in provider.episodes(
            math.ceil(windows / (frames_per_episode - 3)), frames_per_episode
        ):
            episode, frames, labels, previous = None, [], [], None

            def flush():
                name = f"shards/{len(checksums):07}.npz"
                path = stage / name
                with path.with_suffix(".tmp").open("wb") as f:
                    np.savez_compressed(
                        f, frames=np.stack(frames), labels=json.dumps(labels)
                    )
                os.replace(path.with_suffix(".tmp"), path)
                checksums[name] = digest(path)
                episode["shards"].append([name, len(frames)])
                frames.clear()
                labels.clear()

            for snap in sequence:
                snap.validate(provider.profile)
                if provider.source != "observational" and not math.isclose(
                    snap.timestamp, snap.tick / provider.profile.hz, abs_tol=1.0e-7
                ):
                    raise ValueError("simulation time does not match physics tick")
                if episode is None:
                    episode = dict(
                        **{
                            k: getattr(snap, k)
                            for k in (
                                "episode_id",
                                "seed",
                                "config_hash",
                                "renderer_version",
                            )
                        },
                        **snap.provenance,
                        frames=0,
                        shards=[],
                    )
                    if any(e["episode_id"] == snap.episode_id for e in episodes):
                        raise ValueError("duplicate episode")
                elif (
                    snap.episode_id != episode["episode_id"]
                    or snap.seed != episode["seed"]
                    or snap.config_hash != episode["config_hash"]
                    or snap.tick <= previous[0]
                    or provider.source != "observational"
                    and snap.tick != previous[0] + 4
                    or snap.timestamp <= previous[1]
                ):
                    raise ValueError(
                        "episode, clock or configuration changed inside window"
                    )
                previous = snap.tick, snap.timestamp
                frames.append(snap.rgb.copy())
                labels.append(snap.metadata())
                episode["frames"] += 1
                if len(frames) == shard_frames:
                    flush()
                if episode["frames"] >= 4:
                    remaining -= 1
                    if remaining == 0:
                        break
            if frames:
                flush()
            if episode:
                episodes.append(episode)
            if remaining == 0:
                break
        if remaining:
            raise ValueError("provider exhausted before requested windows")
        with (stage / "episodes.jsonl").open("w", encoding="utf8") as f:
            for ep in episodes:
                f.write(json.dumps(ep) + "\n")
        checksums["episodes.jsonl"] = digest(stage / "episodes.jsonl")
        for split, ids in split_episodes(episodes).items():
            name = f"splits/{split}.json"
            write_json(stage / name, ids)
            checksums[name] = digest(stage / name)
        manifest = dict(
            schema=SCHEMA,
            source=provider.source,
            profile=asdict(provider.profile),
            frames=sum(e["frames"] for e in episodes),
            windows=windows,
            sample_offsets_ticks=None
            if provider.source == "observational"
            else [-12, -8, -4, 0],
            checksums=checksums,
        )
        write_json(stage / "manifest.json", manifest)
        stage.rename(out)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)
