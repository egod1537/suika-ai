"""Issue a private, inference-only copy of each original final S0 policy.

This is independent of the older best-validation actors used for the spatial
snapshot bank. Only locally registered parents certified by P0 are eligible.
The training checkpoint and its optimizer never leave the training host.
"""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from experiment_runtime.paths import ROOT, confined, run_dir
from perception.data.schemas import digest
from perception.training.checkpoint import load_run
from planning.policy import Actor, load_actor, spec_from_dict

from .checkpoint_fork import model_hash
from .protocol import FOLDER, read_protocol


def read(path):
    return json.loads(path.read_bytes())


def registered(seed, folder):
    pin = read(FOLDER / "parents.json")[str(seed)]
    reproduction = read(FOLDER / "reproduction.json")[str(seed)]
    report = folder / reproduction["job"] / "baseline_manifest.json"
    if digest(report) != reproduction["sha256"]:
        raise ValueError("P0 manifest changed")
    r = read(report)
    if (
        r["pin"] != pin
        or r["train_seed"] != seed
        or r["counters"]["decisions"] != read_protocol()["s0_decisions"]
        or r["resume"]["worlds_verified"] != 16
        or r["validation_reproduced"] != 24
    ):
        raise ValueError("parent has not been reproduced")
    return pin, r["actor_hash"]


def issue(seed):
    pin, actor_hash = registered(seed, ROOT / "runs")
    src = confined(run_dir(pin["job"], ROOT), "latest.pt")
    if digest(src) != pin["sha256"]:
        raise ValueError("training result changed")
    state = load_run(src)
    protocol = read_protocol()
    if (
        state["identity"]["seed"] != seed
        or state["epoch"] * protocol["decision_batch"] != protocol["s0_decisions"]
    ):
        raise ValueError("not S0")
    spec = state["identity"]["spec"]
    model = Actor(spec_from_dict(spec))
    weights = {key: state["model"][key].detach().cpu() for key in model.state_dict()}
    model.load_state_dict(weights, strict=True)
    if model_hash(model) != actor_hash:
        raise ValueError("different parent weights")
    dst = confined(ROOT, "strategy-exports")
    dst.mkdir(mode=0o700, exist_ok=True)
    path = confined(dst, f"s0-{seed}.weights.pt")
    if not path.exists():
        with NamedTemporaryFile(dir=dst, suffix=".part", delete=False) as stream:
            temp = Path(stream.name)
        try:
            with temp.open("wb") as stream:
                torch.save(
                    dict(format="actor-only-v1", model=weights, spec=spec), stream
                )
            if model_hash(load_actor(temp, digest(temp))) != actor_hash:
                raise ValueError("actor serialization changed")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    sha = digest(path)
    if digest(src) != pin["sha256"] or model_hash(load_actor(path, sha)) != actor_hash:
        raise ValueError("changed actor or checkpoint")
    return Path(path).name, sha


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    for s in read_protocol()["parent_by_train_seed"].values():
        print(*issue(s))
