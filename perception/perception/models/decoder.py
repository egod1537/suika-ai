import math

import torch
import torch.nn.functional as F

from ..contracts import STATES
from .ui_heads import BLANK


def decode(out, geometry, threshold=0.35, limit=128, velocity_valid=True):
    """Decode one frame. Radius is a fraction of board width, velocity is m/s."""
    p = geometry.profile
    prob = out["class_center_logits"][0].detach().sigmoid()
    peaks = (F.max_pool2d(prob, 3, 1, 1) == prob) & (prob >= threshold)
    classes, ys, xs = peaks.nonzero(as_tuple=True)
    scores = prob[classes, ys, xs]
    # One class decision per regressed center. Keep adjacent distinct peaks.
    order = scores.argsort(descending=True)
    values = torch.cat(
        [out[key][0] for key in ("center_offset", "log_radius", "velocity", "omega")],
        dim=0,
    )
    values = values[:, ys[order], xs[order]].T.detach().cpu().tolist()
    cells = torch.stack((classes[order], ys[order], xs[order]), dim=1).cpu().tolist()
    scores = scores[order].cpu().tolist()
    objects, seen = [], set()
    overflow = False
    for (k, y, x), (dx, dy, lr, vx, vy, om), confidence in zip(cells, values, scores):
        if (x, y) in seen:
            continue
        seen.add((x, y))
        wx, wy = geometry.unproject(4 * (x + dx), 4 * (y + dy))
        if not (0 <= wx <= p.width and 0 <= wy <= p.height):
            continue
        radius = math.exp(min(8.0, max(-16.0, lr)))
        if any(
            q["type_id"] == k
            and math.hypot(
                q["center_xy"][0] * p.width - wx, q["center_xy"][1] * p.height - wy
            )
            < 0.45 * min(q["radius_normalized"], radius) * p.width
            for q in objects
        ):
            continue
        if len(objects) == limit:
            overflow = True
            break
        objects.append(
            dict(
                track_id=None,
                type_id=k,
                center_xy=[wx / p.width, wy / p.height],
                radius_normalized=radius,
                velocity_xy=[p.velocity_reference * vx, p.velocity_reference * vy]
                if velocity_valid
                else None,
                omega=10 * om if p.rotation_visible and velocity_valid else None,
                omega_valid=p.rotation_visible and velocity_valid,
                confidence=confidence,
                visibility=None,
            )
        )
    return objects, {
        "overflow": overflow,
        "low_confidence": float(prob.max()) < threshold,
    }


def decode_ui(pred, threshold):
    result, confidence = {}, {}
    for key in ("current_type", "next_type", "gameplay_state", "score", "can_drop"):
        if key not in pred:
            continue
        scores, ids = pred[key][0].detach().softmax(-1).max(-1)
        confidence[key] = float(scores.min())
        value = None
        if confidence[key] >= threshold:
            if key == "gameplay_state":
                value = STATES[int(ids)]
            elif key == "can_drop":
                value = bool(int(ids))
            elif key == "score":
                digits = "".join(
                    " " if n == BLANK else str(n) for n in ids.tolist()
                ).lstrip()
                value = int(digits) if digits.isdigit() else None
            else:
                value = int(ids)
        result[key] = value
    # Some cameras already display the next piece before the drop lock clears.
    # Visibility is a separate observation from readiness.
    result["drop_x"] = (
        float(pred["drop_x"][0])
        if "can_drop" in pred or result["current_type"] is not None
        else None
    )
    return result, confidence
