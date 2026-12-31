"""Seal only calibrated camera weights and an actor with the same public profile."""

from dataclasses import asdict

import torch

from perception.contracts import Profile
from perception.data.schemas import digest, write_json
from perception.training.checkpoint import save

from .policy import load_actor
from .proposal import FORMAT, compatible, load_bundle


def export(c):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a = c.input("checkpoint")
    v = c.input("dataset")
    sha = digest(a)
    actor = load_actor(a, sha)
    spec = actor.spec
    policy = torch.load(a, map_location="cpu", weights_only=True)
    vision = torch.load(v, map_location="cpu", weights_only=True)
    p = Profile(**vision["identity"]["profile"])
    compatible(p, spec)
    if not vision.get("inference", {}).get("calibrated"):
        raise ValueError("calibrated perception required")
    if any(k.startswith("critic.") for k in policy["model"]):
        raise ValueError("critic leakage")
    identity = dict(
        actor_sha256=sha,
        vision_sha256=digest(v),
        policy=policy["identity"],
        perception=vision["identity"],
        vision_revision=vision["revision"],
        actor_step=policy["step"],
        policy_id=policy["policy_id"],
        revision=c.req.git_commit,
    )
    meta = dict(
        format=FORMAT,
        identity=identity,
        spec=asdict(spec),
        camera=asdict(p),
        inference=vision["inference"]
        | dict(ui_threshold=vision["baseline"]["ui_threshold"]),
        size=vision["baseline"]["size"],
        normalization=dict(
            position=[spec.width, spec.height],
            velocity=spec.velocity_reference,
            private_timers=False,
        ),
        decoder=dict(
            type="drop",
            bins=spec.actions,
            epsilon=spec.epsilon,
            origin="bottom-left",
            wait=False,
        ),
    )
    path = c.path / "rgb.weights.pt"
    save(path, dict(**meta, model=policy["model"], vision=vision["model"]))
    checksum = digest(path)
    restored = load_bundle(path, checksum)
    for k, v in actor.state_dict().items():
        if not torch.equal(v, restored.actor.state_dict()[k]):
            raise ValueError("changed actor")
    write_json(c.path / "bundle.json", dict(**meta, bundle_sha256=checksum, frames=4))
    c.output("policy-bundle", "rgb.weights.pt")
    c.output("bundle-manifest", "bundle.json")
    return dict(
        bundle_bytes=path.stat().st_size,
        actor_parameters=sum(x.numel() for x in actor.parameters()),
        vision_parameters=sum(x.numel() for x in restored.predictor.model.parameters()),
        critic_parameters=0,
        action_bins=spec.actions,
        frames=4,
        calibrated=True,
    )
