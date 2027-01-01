"""Build and verify isolated edge-attention candidates, without scheduling or training."""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiment_runtime.contracts import digest_obj
from experiment_runtime.studies import FOLDER, matrix, resolve
from planning.long_horizon.public_records import export

from .policy import EDGE_ENCODERS, ActorCritic, pack, spec_from_dict, tensor_inputs
from .spatial.futures import new_world, step
from .study_policy import policy_for

FILE = FOLDER / "edge_attention.json"
PROBE_SEED = 1730301


def candidate(name="a05s", stage="smoke"):
    """No changes to the shared training matrix or service admission limits."""
    config = json.loads(FILE.read_bytes())
    m = matrix()
    if (
        config["scheduler_enabled"]
        or set(config["variants"]) & set(m["enabled"])
        or {q["encoder"] for q in config["variants"].values()} != set(EDGE_ENCODERS)
    ):
        raise ValueError("unexpected execution plan")
    baseline = config["baseline"]
    if name != baseline:
        model = config["variants"][name]
        change = copy.deepcopy(m["variants"][baseline])
        change["model.encoder"] = model["encoder"]
        m["variants"][name] = change
    study = resolve(m, name, stage)
    if (
        any(study["model"][k] != v for k, v in config["comparison"].items())
        or study["env"]["fixed_hold_ticks"] != config["hold_ticks"]
        or study["env"]["drop_positions"] != config["positions"]
    ):
        raise ValueError("different A02S control")
    return study


def public_batch():
    """Small engine observations at fixed intervals. No sampled or learned policy."""
    w, p = new_world()
    ob, _ = w.reset(PROBE_SEED)
    data = [pack(ob)]
    for i in range(21):
        ob, _, term, cut, _ = step(w, int((53 + i * 191) % p.actions))
        if term or cut:
            raise ValueError("unexpected short trajectory")
        if i in (0, 5, 12, 20):
            data.append(pack(ob))
    batch = {k: np.stack([q[k] for q in data]) for k in data[0]}
    return tensor_inputs(batch)


def check(folder):
    config = json.loads(FILE.read_bytes())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    b = public_batch()
    active = b["object_mask"]
    result = {}
    for label in [config["baseline"], *config["variants"]]:
        spec = policy_for(candidate(label))
        if spec_from_dict(asdict(spec)) != spec:
            raise ValueError("model description does not round trip")
        torch.manual_seed(PROBE_SEED)
        net = ActorCritic(spec).eval()
        output = net(b)
        count = sum(t.numel() for t in net.parameters())
        if label == config["baseline"]:
            ref = net
            expected = [q.detach() for q in output]
            result[label] = dict(parameters=count)
            continue
        weights = net.state_dict()
        if any(not torch.equal(w, weights[k]) for k, w in ref.state_dict().items()):
            raise ValueError("base initialization changed")
        if not all(torch.equal(a, c) for a, c in zip(expected, output, strict=True)):
            raise ValueError("not initially equivalent")
        with torch.no_grad():
            cached = net(b, queries=net.surface_features(b))
            if not all(
                torch.equal(a, c) for a, c in zip(cached, expected, strict=True)
            ):
                raise ValueError("cached policy mismatch")
        (output[0].square().mean() + output[1].square().mean()).backward()
        layers = net.set_encoder.edge_bias
        grad = [layer.net[-1].weight.grad.abs().max().item() for layer in layers]
        if any(not np.isfinite(g) or g <= 0 for g in grad):
            raise ValueError("relation gradient missing")
        # Test the active bias separately. Never update, save or export learned parameters.
        with torch.no_grad():
            for layer in layers:
                layer.net[-1].weight.normal_(std=0.15)
            live = net(b)
            shuffled = dict(b)
            order = torch.randperm(active.shape[1])
            for key in ("objects", "object_mask", "feature_valid", "confidence"):
                shuffled[key] = b[key][:, order]
            reordered = net(shuffled)
            garbage = {k: v.clone() for k, v in b.items()}
            garbage["objects"][~active] = float("nan")
            garbage["confidence"][~active] = float("nan")
            garbage["feature_valid"][~active] = True
            padded = net(garbage)

            def diff(x, y):
                return max(
                    float((a - c).abs().max()) for a, c in zip(x, y, strict=True)
                )

            delta = diff(live, expected)
            perm = diff(live, reordered)
            pad = diff(live, padded)
            if (
                not np.isfinite([delta, perm, pad]).all()
                or delta <= 0
                or perm > 1e-5
                or pad != 0
            ):
                raise ValueError("invalid relation geometry")
        result[label] = dict(
            parameters=count,
            encoder=spec.encoder,
            shared_identical=True,
            initial_max_error=0,
            cached_max_error=0,
            output_projection_grad_max=grad,
            perturbed_permutation_max_error=perm,
            perturbed_padding_max_error=pad,
            perturbed_change=delta,
        )
    if len({result[k]["parameters"] for k in config["variants"]}) != 1:
        raise ValueError("unequal relation budget")
    report = dict(
        usage="CPU functional checks only, no policy evaluation",
        seed=PROBE_SEED,
        config=digest_obj(config),
        torch=str(torch.__version__),
        object_counts=active.sum(1).tolist(),
        models=result,
        optimizer_steps=0,
        registered_jobs=0,
    )
    export(folder / "edge-attention.json", report)
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("../docs/research/v01"))
    check(ap.parse_args().output)
