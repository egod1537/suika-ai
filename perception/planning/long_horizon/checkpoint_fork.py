"""Read only pinned, locally produced training states. Never unpickle arbitrary uploads."""

import hashlib
from dataclasses import asdict

import torch

from perception.data.schemas import digest
from perception.training.checkpoint import load_run


def model_hash(model, *, actor=True):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if actor and name.startswith(("critic.", "auxiliary.")):
            continue
        h.update(name.encode())
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def parent(c, spec, study):
    from experiment_runtime.strategy import PARENTS

    pin = study["s0"]
    if pin not in PARENTS.values() or c.req.checkpoint_id != pin["id"]:
        raise ValueError("wrong S0 checkpoint")
    path = c.input("checkpoint")
    if (
        path.parent.name != pin["job"]
        or path.name != "latest.pt"
        or digest(path) != pin["sha256"]
    ):
        raise ValueError("S0 does not match pinned training run")
    state = load_run(path)
    identity = state["identity"]
    original = state["arguments"]["study"]
    if (
        identity["algorithm"] != "ppo"
        or identity["spec"] != asdict(spec)
        or PARENTS[str(identity["seed"])] != pin
        or original["experiment"]["id"] != "a00"
        or original["ppo"] != study["ppo"]
        or original["model"] != study["model"]
        or original["reward"] != study["reward"]
        or state["extra"]["counters"]["decisions"] != 999424
        or not all(
            torch.isfinite(tensor).all().item() for tensor in state["model"].values()
        )
    ):
        raise ValueError("S0 training contract changed")
    return state
