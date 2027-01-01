import hashlib
import json
import os
import random
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..contracts import SCHEMA, SIM_SCHEMA, Profile
from ..data.schemas import digest, write_json
from ..models.model import PerceptionModel


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GIT_REVISION", "unknown")


def identity(config, dataset):
    lock = Path(__file__).resolve().parents[2] / "uv.lock"
    return dict(
        schema=dataset.profile.schema,
        revision=revision(),
        split_hashes={
            name: sha
            for name, sha in dataset.manifest["checksums"].items()
            if name.startswith("splits/")
        },
        generator_revision=dataset.manifest.get("commit"),
        dataset_hash=dataset.hash,
        config_hash=config_hash(config),
        lock_hash=digest(lock),
        profile=asdict(dataset.profile),
    )


def save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        # This file was created in this call. A bad save cannot evict latest.
        checked = torch.load(
            tmp, map_location="cpu", weights_only=path.name.endswith(".weights.pt")
        )
        if (
            checked["identity"] != state["identity"]
            or checked.get("step") != state.get("step")
            or checked["model"].keys() != state["model"].keys()
        ):
            raise ValueError("invalid checkpoint readback")
        if not all(torch.isfinite(v).all().item() for v in checked["model"].values()):
            raise FloatingPointError("nonfinite weights")
        del checked
        if path.name == "latest.pt" and path.exists():
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as previous:
                backup = Path(previous.name)
            try:
                shutil.copyfile(path, backup)
                if digest(backup) != digest(path):
                    raise IOError("checkpoint backup checksum mismatch")
                with backup.open("rb+") as f:
                    os.fsync(f.fileno())
                os.replace(backup, path.with_name("previous.pt"))
            finally:
                backup.unlink(missing_ok=True)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def rng_state(device):
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        mps=torch.mps.get_rng_state() if device == "mps" else None,
    )


def restore_rng(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["mps"] is not None:
        torch.mps.set_rng_state(s["mps"])


def load_run(path):
    # Optimizer checkpoints contain Python RNG tuples. Only load trusted local runs.
    return torch.load(path, map_location="cpu", weights_only=False)


def export(path, state):
    save(
        path,
        {k: state[k] for k in ("model", "identity", "baseline", "source", "revision")},
    )
    write_json(
        Path(path).with_name("export.json"),
        dict(
            sha256=digest(path),
            identity=state["identity"],
            baseline=state["baseline"],
            config=state["config"],
            revision=state["revision"],
            epoch=state["epoch"],
            step=state["step"],
            format="PyTorch weights_only",
            input="RGB with relative seconds and frame-valid mask",
        ),
    )


def inference_model(path, device):
    if str(path).endswith(".weights.pt"):
        state = torch.load(path, map_location="cpu", weights_only=True)
    else:
        state = load_run(path)
    if state["identity"]["schema"] not in (SCHEMA, SIM_SCHEMA):
        raise ValueError("unsupported observation schema")
    p = Profile(**state["identity"]["profile"])
    if state["identity"]["schema"] != p.schema:
        raise ValueError("checkpoint profile/schema conflict")
    model = PerceptionModel(p).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), p, state
