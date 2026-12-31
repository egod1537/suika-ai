"""Symmetric spatial queries over the public silhouette. No lookahead or dynamics."""

import torch
from torch import nn


def sides(x, bins):
    """Two offsets, repeating the edge at either wall without wraparound."""
    n = x.shape[1]
    if not 1 <= bins < n:
        raise ValueError("invalid neighbourhood width")
    left = torch.cat((x[:, :1].expand(-1, bins, -1), x[:, :-bins]), 1)
    right = torch.cat((x[:, bins:], x[:, -1:].expand(-1, bins, -1)), 1)
    return left, right


class ProfileLayer(nn.Module):
    """A shared comparison of local extrema at two physical scales."""

    def __init__(self, spec):
        super().__init__()
        # One diameter of the smallest and of the largest spawnable fruit.
        span = spec.x_bounds[1] - spec.x_bounds[0]
        self.offsets = tuple(
            min(511, max(1, round(2 * r * 511 / span)))
            for r in (spec.radii[0], spec.radii[spec.spawnable - 1])
        )
        self.reduce = nn.Linear(32, 8)
        self.project = nn.Linear(32, 32, bias=False)

    def forward(self, x):
        u = torch.nn.functional.silu(self.reduce(x))
        neighbors = []
        for bins in self.offsets:
            left, right = sides(u, bins)
            neighbors.extend(
                [torch.minimum(left, right) - u, torch.maximum(left, right) - u]
            )
        return x + self.project(torch.cat(neighbors, -1))


def flank_features(spec, basic, x, curr, size, active, dx, contour, exposed):
    """One plane per bin, in world-space ratios. Keep a direct view of the other flank.

    Objects on both sides bounding the opening can have nearly equal contours.
    Sample the existing visible profile one and two fruit radii away. No
    integration of contact, motion or future poses enters the actor.
    """
    aspect = spec.width / spec.height
    peak = basic[..., 5]
    diameter = (2 * size * aspect).clamp_min(1.0e-5)
    ids = x[..., 4:]
    current = torch.nn.functional.pad(curr, (0, spec.types - spec.spawnable))
    larger = (ids[..., 1:] * current[:, None, :-1]).sum(-1)[:, None]
    smaller = (ids[..., :-1] * current[:, None, 1:]).sum(-1)[:, None]
    beyond = (ids[..., 2:] * current[:, None, :-2]).sum(-1)[:, None]
    # A support with center to the left has a positive offset.
    from_left = torch.where(active & (dx > 0), contour, 0.0).amax(-1)
    from_right = torch.where(active & (dx < 0), contour, 0.0).amax(-1)
    second = torch.minimum(from_left, from_right)
    near_both = torch.where(
        second > 0, (1 - (peak - second) / diameter).clamp(0, 1), 0.0
    )
    fields = [
        (exposed * larger).amax(-1),
        (exposed * smaller).amax(-1),
        (exposed * beyond).amax(-1),
        near_both,
        (exposed * dx.abs()).amax(-1),
    ]
    width = spec.x_bounds[1] - spec.x_bounds[0]
    bins = size * spec.width * 511 / width
    actions = torch.arange(512, device=peak.device)[None, :]
    for factor in (1, 2):
        shift = (bins * factor).round().long().clamp(1, 511)
        l = (actions - shift).clamp_min(0)
        r = (actions + shift).clamp_max(511)
        a = peak.gather(1, l)
        b = peak.gather(1, r)
        # Heights relative to the candidate in current diameters. Preserve
        # support identity at a tie by taking the union over the lower sides.
        lower = torch.minimum(a, b)
        upper = torch.maximum(a, b)

        def on_lower(v):
            return torch.maximum(
                v.gather(1, l) * (a <= lower + 1e-5),
                v.gather(1, r) * (b <= lower + 1e-5),
            )

        fields.extend(
            [
                ((lower - peak) / diameter).clamp(-1, 1),
                ((upper - peak) / diameter).clamp(-1, 1),
                on_lower(basic[..., 9]),
                on_lower(basic[..., 10]),
                on_lower(fields[0]),
            ]
        )
    return torch.stack(fields, -1)


class ProfileValue(nn.Module):
    """A critic-only residual for the current range of visible drop options.

    A zero initial residual preserves the original actor, value and initialization
    RNG. The policy itself never consumes the pooled surface or learned weights.
    """

    channels = 17

    def __init__(self, width):
        super().__init__()
        self.pooled = nn.Linear(width, 1)
        self.weight = nn.Parameter(torch.zeros(self.channels * 3, 1))

    def reset_parameters(self):
        self.pooled.reset_parameters()
        nn.init.zeros_(self.weight)

    @staticmethod
    def summary(queries, legal):
        valid = legal[:, :512, None]
        q = queries[:, :, : ProfileValue.channels]
        denom = valid.float().sum(1)
        zero = q.new_zeros(())
        mean = torch.where(valid, q, zero).sum(1) / denom.clamp_min(1)
        low = q.masked_fill(~valid, 1e4).amin(1)
        high = q.masked_fill(~valid, -1e4).amax(1)
        bounds = torch.where(denom > 0, torch.cat((low, high), -1), zero)
        return torch.cat((mean, bounds), -1)

    def forward(self, h, queries, legal):
        return self.pooled(h) + self.summary(queries, legal) @ self.weight
