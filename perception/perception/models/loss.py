import math

import torch
import torch.nn.functional as F

from ..contracts import STATES
from .ui_heads import BLANK, DIGITS


def targets(objects, ui, geometry):
    w, h = [(s + 3) // 4 for s in geometry.size]
    p = geometry.profile
    hm = torch.zeros(p.types, h, w)
    data = {
        key: torch.zeros(ch, h, w)
        for key, ch in dict(center_offset=2, log_radius=1, velocity=2, omega=1).items()
    }
    counts = torch.zeros(1, h, w)
    invalid = torch.zeros_like(counts, dtype=torch.bool)
    vel, rot = torch.zeros_like(counts), torch.zeros_like(counts)
    for o in objects:
        u, v = [x / 4 for x in geometry.project(o.x, o.y)]
        if o.visible_fraction <= 0 or not (0 <= u < w and 0 <= v < h):
            continue
        x, y = int(u), int(v)
        sigma = max(0.65, o.radius / p.width * geometry.box[2] / 12)
        r = math.ceil(3 * sigma)
        l, t, rr, b = max(0, x - r), max(0, y - r), min(w, x + r + 1), min(h, y + r + 1)
        g = torch.exp(
            -((torch.arange(t, b)[:, None] - y) ** 2 + (torch.arange(l, rr) - x) ** 2)
            / (2 * sigma**2)
        )
        region = hm[o.type_id, t:b, l:rr]
        region.copy_(torch.maximum(region, g))
        counts[0, y, x] += 1
        if not o.regression_valid:
            invalid[0, y, x] = True
        if counts[0, y, x] > 1 or not o.regression_valid:
            continue
        data["center_offset"][:, y, x] = torch.tensor([u - x, v - y])
        data["log_radius"][0, y, x] = math.log(o.radius / p.width)
        if o.vx is not None and o.vy is not None:
            data["velocity"][:, y, x] = torch.tensor(
                [o.vx / p.velocity_reference, o.vy / p.velocity_reference]
            )
            vel[0, y, x] = 1
        if p.rotation_visible and o.omega is not None:
            data["omega"][0, y, x] = o.omega / 10
            rot[0, y, x] = 1
    valid = (counts == 1) & ~invalid
    score = ui.get("score")
    digits = [-1] * DIGITS
    if isinstance(score, int) and 0 <= score < 10**DIGITS:
        digits = [BLANK] * (DIGITS - len(str(score))) + list(map(int, str(score)))
    state = ui.get("gameplay_state")
    labels = {
        k: torch.tensor(ui[k] if ui.get(k) is not None else -1)
        for k in ("current_type", "next_type")
    }
    labels.update(
        can_drop=torch.tensor(
            int(ui["can_drop"]) if ui.get("can_drop") is not None else -1
        ),
        score=torch.tensor(digits),
        gameplay_state=torch.tensor(STATES.index(state) if state in STATES else -1),
        drop_x=torch.tensor(
            float(ui["drop_x"]) if ui.get("drop_x") is not None else -1.0
        ),
    )
    return dict(
        **data,
        heatmap=hm,
        valid=valid,
        velocity_mask=valid * vel,
        omega_mask=valid * rot,
        collisions=(counts - 1).clamp_min(0).sum(),
        ui=labels,
    )


def masked_mean(values, mask):
    mask = mask.expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1)


def losses(out, target, weights, *, class_weights=None):
    logits, truth = out["class_center_logits"], target["heatmap"]
    prob = logits.sigmoid()
    pos = truth.eq(1)
    focal = -pos.float() * (1 - prob).square() * F.logsigmoid(logits)
    focal -= (~pos).float() * (1 - truth) ** 4 * prob.square() * F.logsigmoid(-logits)
    if class_weights is not None:
        if class_weights.shape != (truth.shape[1],):
            raise ValueError("wrong number of class weights")
        focal = focal * class_weights.view(1, -1, 1, 1)
    parts = {"heatmap": focal.sum() / pos.sum().clamp_min(1)}
    for name, head, mask in (
        ("offset", "center_offset", "valid"),
        ("radius", "log_radius", "valid"),
        ("velocity", "velocity", "velocity_mask"),
        ("omega", "omega", "omega_mask"),
    ):
        parts[name] = masked_mean(
            F.smooth_l1_loss(out[head], target[head], reduction="none"), target[mask]
        )
    # Quality is the predicted center's subcell proximity to its target (in grid units).
    error = (
        (out["center_offset"].detach() - target["center_offset"])
        .square()
        .sum(1, keepdim=True)
    )
    parts["quality"] = masked_mean(
        F.binary_cross_entropy_with_logits(
            out["quality"], (-error).exp(), reduction="none"
        ),
        target["valid"],
    )
    ui_loss = logits.new_zeros(())
    for key, pred in out["ui"].items():
        label = target["ui"][key].flatten()
        mask = label >= 0
        if key == "drop_x":
            loss = F.smooth_l1_loss(pred, label, reduction="none")
        else:
            loss = F.cross_entropy(
                pred.reshape(-1, pred.shape[-1]), label.clamp_min(0), reduction="none"
            )
        ui_loss = ui_loss + masked_mean(loss, mask)
    parts["ui"] = ui_loss
    return sum(weights[k] * v for k, v in parts.items()), parts
