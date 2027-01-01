"""Standalone 41-position controller. Only public tensors and model weights.

No simulator, search, replay metadata or training imports in this module.
The frozen surface encoder uses shared weights at the 41 physical coordinates.
"""

import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from planning.policy import Actor, PolicySpec, pack, tensor_inputs

BINS = 41
VERSION = "classic-public-41-student-v1"
CHANNELS = 64


def batch(inputs):
    """The same public input contract as the parent. No pointer or timers."""
    chosen = ("objects", "object_mask", "global", "action_mask")
    return tensor_inputs(
        pack({k: np.stack([ob[k] for ob in inputs]) for k in chosen}, observable=True)
    )


def resample(parent, coordinates):
    """Use a freshly loaded parent. Replace just its non-trainable query grid."""
    spec = parent.spec
    x = torch.as_tensor(coordinates, dtype=torch.float64)
    if (
        spec.actions != 512
        or spec.head != "surface"
        or spec.spawnable != 5
        or spec.types != 11
        or spec.version != "classic-public-512-v1"
        or tuple(x.shape) != (BINS,)
        or not torch.allclose(
            x, torch.linspace(*spec.x_bounds, BINS, dtype=x.dtype), atol=1e-6, rtol=0
        )
    ):
        raise ValueError(
            "expected 41 uniform Classic coordinates and a shared surface head"
        )
    parent.points = (x / spec.width).float().expand(5, -1).clone()
    return parent.eval().requires_grad_(False)


def shape_fields(parent, b):
    """Project a vertical first contact, its neighbours and the visible next token."""
    s = parent.spec.spawnable
    g = torch.where(b["global_valid"], b["globals"], 0.0)
    valid = b["object_mask"] & b["feature_valid"][:, :, :2].all(-1)
    x = torch.where(b["feature_valid"] & valid.unsqueeze(-1), b["objects"], 0.0)
    kinds = x[:, :, 4:]
    radius = kinds @ parent.radii
    keep = valid & (radius > 0)
    pos = parent.points[0][None, :, None]
    dx = pos - x[:, None, :, 0]
    aspect = parent.spec.width / parent.spec.height

    def project(token):
        size = token @ parent.radii[:s]
        reach = radius[:, None, :] + size[:, None, None]
        norm = dx / reach.clamp_min(1e-5)
        touching = keep[:, None, :] & (norm.abs() < 1)
        y = x[:, None, :, 1] + (1 - norm.square()).clamp_min(0).sqrt() * reach * aspect
        contour = torch.where(touching, y, 0.0)
        peak = contour.amax(-1)
        # Ties must not depend on the order of equivalent objects.
        hit = touching & (contour >= peak[:, :, None] - 1e-5)
        w = hit.float() / hit.float().sum(-1, keepdim=True).clamp_min(1.0)
        first = w @ kinds
        same = (first[:, :, :s] * token[:, None, :]).sum(-1)
        higher = (first[:, :, 1 : s + 1] * token[:, None, :]).sum(-1)
        side = (w * norm).sum(-1)
        return torch.stack([peak, same, higher, side], -1), first, w

    cur, kind, w = project(g[:, :s])
    nxt, _, _ = project(g[:, s : 2 * s])
    # Projected first-contact motion. No private body identifiers or timers.
    motion = ((w @ x[:, :, 2:4]) * 8).clamp(-2.0, 2.0)
    global_fields = g[:, : 2 * s][:, None, :].expand(-1, BINS, -1)
    upper = (x[:, :, 1] + radius * aspect).masked_fill(~keep, 0.0)
    global_height = upper.amax(1)[:, None].expand(-1, BINS)
    occupancy = (radius.square() * keep).sum(1)[:, None].expand(-1, BINS)
    return torch.cat(
        [
            cur,
            nxt,
            kind,
            motion,
            global_fields,
            global_height.unsqueeze(-1),
            occupancy.unsqueeze(-1),
        ],
        -1,
    )


def static_features(parent, b):
    return torch.cat((parent.surface_features(b), shape_fields(parent, b)), -1)


def add_prior(parent, b, static):
    h = parent.encode(b)
    q = parent.surface_scores(static[..., :17], h)
    prior = (q - q.mean(1, keepdim=True)).clamp(-10.0, 10.0)
    return torch.cat([static, prior.unsqueeze(-1)], -1)


class Block(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.branch = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, 3, dilation=dilation, padding=dilation),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x):
        return x + self.branch(x)


class Ranker(nn.Module):
    """Score nearby actions with shared filters and pooled board context."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(51, CHANNELS, 1),
            *[Block(CHANNELS, d) for d in (1, 2, 4, 8)],
            nn.GroupNorm(8, CHANNELS),
            nn.SiLU(),
            nn.Conv1d(CHANNELS, 3, 1),
        )
        self.prior = nn.Parameter(torch.tensor(0.35))

    def forward(self, features):
        if features.shape[1:] != (41, 51):
            raise ValueError("expected 41 position queries")
        policy, first, safety = self.network(features.transpose(1, 2)).unbind(1)
        return policy + self.prior * features[:, :, -1], first, safety


class Student(nn.Module):
    def __init__(self, parent, ranker):
        super().__init__()
        self.parent = parent
        self.ranker = ranker

    def forward(self, b):
        if b["action_mask"].shape[-1] != BINS:
            raise ValueError("wrong resolution")
        x = add_prior(self.parent, b, static_features(self.parent, b))
        return self.ranker(x)[0]

    @torch.inference_mode()
    def action(self, ob):
        b = batch([ob])
        q = self(b)
        if not torch.isfinite(q).all() or not b["action_mask"].all():
            raise ValueError("invalid decision")
        return int(q[0].argmax())

    def payload(self, metadata):
        return {
            "format": VERSION,
            "parent_spec": asdict(self.parent.spec),
            "model": self.state_dict(),
            "metadata": metadata,
        }


def load(path, expected):
    with Path(path).open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError("changed student")
        src.seek(0)
        raw = torch.load(src, weights_only=True, map_location="cpu")
    if raw["format"] != VERSION:
        raise ValueError("unknown student")
    spec = PolicySpec(**raw["parent_spec"])
    original = resample(Actor(spec), np.linspace(*spec.x_bounds, BINS))
    student = Student(original, Ranker())
    student.load_state_dict(raw["model"], strict=True)
    if not all(torch.isfinite(t).all() for t in student.state_dict().values()):
        raise ValueError("non-finite parameters")
    x = student.parent.points.double() * spec.width
    if not torch.allclose(
        x,
        torch.linspace(*spec.x_bounds, BINS, dtype=x.dtype)[None, :],
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError("incorrect student coordinates")
    return student.eval().requires_grad_(False), raw["metadata"]
