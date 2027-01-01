"""Tensor geometry from the current visible board. Lengths scaled by width or height."""

import torch


def feature_width(spec):
    extra = {
        "S0": 0,
        "S1": 6,
        "S2": 9,
        "S3": 7,
        "S4": 6,
        "spatial_v0_1": 9,
        "spatial_control": 9,
    }[spec.strategy]
    return (
        int(spec.encoder != "existing")
        + extra
        + {"F2": 6, "F3": 12}.get(spec.feature_set, 0)
    )


def relations(b, x, v, spec, r):
    # row i, column j correspond to source and possible neighbour.
    a = spec.width / spec.height
    delta = x[:, None, :, :2] - x[:, :, None, :2]
    dx, dy = delta[..., 0], delta[..., 1] / a
    d = (dx.square() + dy.square()).sqrt()
    gap = d - r[:, :, None] - r[:, None, :]
    mask = b["object_mask"] & v[..., :2].all(-1)
    different = ~torch.eye(x.size(1), dtype=torch.bool, device=x.device)[None]
    valid = mask[:, :, None] & mask[:, None, :] & different
    near = (gap <= spec.contact_gap / spec.width) & valid
    ids = x[..., 4 : 4 + spec.types]
    same = ((ids @ ids.transpose(1, 2)) > 0.5) & valid
    support = near & (dy < 0)
    block = (dx.abs() < r[:, :, None] + r[:, None, :]) & (dy > 0) & valid
    return dx, dy, d, gap, valid, near, same, support, block


def features(b, x, v, spec, radii):
    """Padding and invalid fields are zeroed before any geometric operation."""
    mask = b["object_mask"] & v[..., :2].all(-1)
    r = x[..., 4 : 4 + spec.types] @ radii
    out = [r[..., None]] if spec.encoder != "existing" else []
    if spec.feature_set in ("F2", "F3"):
        k = 3 if spec.feature_set == "F2" else 6
        ok = b["motion_valid"][..., :k] & mask[..., None]
        out.extend([torch.where(ok, b["motion"][..., :k], 0.0), ok.float()])
    s = spec.strategy
    if s == "S0":
        return out
    if s in ("spatial_v0_1", "spatial_control"):
        return out + [torch.where(mask[..., None], b["spatial_objects"], 0.0)]
    a = spec.width / spec.height
    u, y = x[..., 0], x[..., 1]
    top = y + r * a
    margin = spec.danger_line / spec.height - top
    left = u - r
    right = 1 - u - r
    big = (x[..., -2:].sum(-1) > 0.5) & mask

    def broadcast(z):
        return z[:, None].expand_as(y)

    if s == "S1":
        fields = [
            left,
            right,
            y - r * a,
            margin,
            torch.where(big, top, 0.0),
            broadcast(torch.where(mask, margin, 1.0).amin(1)),
        ]
    elif s == "S4":
        corner = torch.minimum(left, right)
        low = big.float() * (1 - top).clamp(0, 1) * (1 - corner).clamp(0, 1)
        # Same score under a mirror, swapping the side assignment.
        opposite = (u[:, :, None] - 0.5) * (u[:, None, :] - 0.5) < 0
        alt = opposite & mask[:, None, :]
        fields = [
            big.float(),
            low,
            (u - 0.5).abs(),
            torch.where(alt, top[:, None, :], 0.0).amax(-1),
            torch.where(alt, low[:, None, :], 0.0).amax(-1),
            broadcast((r.square() * mask).sum(1) * torch.pi * a),
        ]
    else:
        dx, dy, d, gap, valid, near, same, support, block = relations(b, x, v, spec, r)
        if s == "S2":
            # Nearest peer by surface gap, pooling all exact ties symmetrically.
            best = torch.where(same, gap, 4.0).amin(-1)
            nearest = same & (gap <= best[..., None] + 1.0e-6)
            weights = nearest.float() / nearest.float().sum(-1, keepdim=True).clamp_min(
                1
            )
            has = same.any(-1)
            known = v[..., 2:4].all(-1)
            dv = x[:, None, :, 2:4] - x[:, :, None, 2:4]
            pair_ok = known[:, :, None] & known[:, None, :]
            speed = torch.where(pair_ok, dv.square().sum(-1).sqrt(), 0.0)
            tx = (dx * weights).sum(-1)
            ty = (dy * weights).sum(-1)
            # Intervening disks intersecting the open centre-to-centre segment.
            t = (dx * tx[..., None] + dy * ty[..., None]) / (
                tx.square() + ty.square()
            ).clamp_min(1.0e-7)[..., None]
            miss = (dx - t * tx[..., None]).square() + (dy - t * ty[..., None]).square()
            jam = (
                valid & ~nearest & (t > 0) & (t < 1) & (miss < r[:, None, :].square())
            ).any(-1)
            fields = [
                has.float(),
                torch.where(has, best, 0.0),
                near.float().sum(-1) / 8.0,
                support.float().sum(-1) / 4.0,
                (speed * weights).sum(-1),
                (pair_ok.float() * weights).sum(-1),
                tx.abs(),
                ty,
                (has & ~jam).float(),
            ]
        else:
            above = torch.where(block, top[:, None, :], 0.0).amax(-1)
            # Local landing silhouette from current publicly displayed shape.
            size = (b["globals"][:, : spec.spawnable] @ radii[: spec.spawnable])[
                :, None
            ]
            reach = (size.unsqueeze(-1) + r[:, None, :]).square() - dx.square()
            contour = y[:, None, :] + reach.clamp_min(0.0).sqrt() * a
            landing = torch.where((reach >= 0) & mask[:, None, :], contour, 0.0).amax(
                -1
            )
            left_gap = torch.where(valid & (dx < 0), gap, 1.0).amin(-1)
            right_gap = torch.where(valid & (dx > 0), gap, 1.0).amin(-1)
            fields = [
                above,
                landing,
                margin,
                torch.minimum(left_gap, left),
                torch.minimum(right_gap, right),
                ((r < 0.1) & (left_gap < 0.03) & (right_gap < 0.03)).float(),
                broadcast((r.square() * mask).sum(1) * torch.pi * a),
            ]
    out.append(torch.where(mask[..., None], torch.stack(fields, -1), 0.0))
    return out
