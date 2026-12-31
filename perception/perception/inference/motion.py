"""Optional causal motion head. Inputs contain only pixels and detector tracks."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

FIELDS = ("vx", "vy", "theta", "omega", "ax", "ay", "alpha")


def derivative(points):
    """Endpoint difference, causal least-squares slope, and change of velocity."""
    if len(points) < 2:
        return {}
    t = np.asarray([p[0] for p in points])
    xy = np.asarray([p[1] for p in points])
    dt = np.diff(t)
    if not np.isfinite(t).all() or np.any(dt <= 0):
        raise ValueError("monotone sample clock required")
    vel = np.diff(xy, axis=0) / dt[:, None]
    z = t - t.mean()
    out = dict(difference=vel[-1], fit=(z @ xy) / (z @ z))
    if len(t) >= 3:
        out["acceleration"] = (vel[-1] - vel[-2]) / (0.5 * (dt[-1] + dt[-2]))
    return out


@dataclass
class Observed:
    features: np.ndarray
    chips: np.ndarray | None
    estimates: dict
    orientation: bool


class History:
    """Discard unmatched tracks immediately. A new track starts with one sample."""

    def __init__(self, settings, profile):
        self.s = settings
        self.p = profile
        self.scale = np.array([profile.width, profile.height])
        self.last = {}

    def update(self, board, objects, timestamp, *, pixels):
        if not np.isfinite(timestamp):
            raise ValueError("invalid clock")
        s, p = self.s, self.p
        image = Image.fromarray(board) if pixels else None
        if image and s["source_width"]:
            w = s["source_width"]
            image = image.resize(
                (w, round(image.height * w / image.width)), Image.Resampling.BILINEAR
            )
        keep = {}
        out = []
        for obj in objects:
            tag = obj["track_id"]
            if tag in keep:
                raise ValueError("duplicate detection track")
            k = obj["type_id"]
            xy = np.asarray(obj["center_xy"]) * self.scale
            radius = obj["radius_normalized"] * p.width
            if radius <= 0 or not np.isfinite([*xy, radius]).all():
                raise ValueError("invalid detection")
            patch = None
            orientation = False
            if image:
                x, y = xy
                side = s["crop"] * radius
                # Pixels increase downwards. Boxes are centered on detections only.
                box = (
                    (x - side) * image.width / p.width,
                    (1 - (y + side) / p.height) * image.height,
                    (x + side) * image.width / p.width,
                    (1 - (y - side) / p.height) * image.height,
                )
                edge = s["patch"]
                patch = np.asarray(
                    image.transform(
                        (edge, edge),
                        Image.Transform.EXTENT,
                        box,
                        Image.Resampling.BILINEAR,
                    )
                )
                orientation = (
                    k not in s["symmetric_types"]
                    and float(patch.astype(np.float32).std(axis=(0, 1)).mean())
                    >= s["min_contrast"]
                    and obj["confidence"] >= s["min_confidence"]
                )
            items = self.last.get(tag, [])
            if items:
                previous = items[-1]
                gap = timestamp - previous[0]
                if (
                    k != previous[2]
                    or not 0 < gap <= s["stride"] / p.hz + 1e-7
                    or np.linalg.norm(xy - previous[1]) > s["max_speed"] * gap
                ):
                    items = []
            direct = obj.get("cnn_velocity_xy")
            entry = (timestamp, xy, k, patch, direct, obj["confidence"])
            items = (items + [entry])[-s["history"] :]
            keep[tag] = items
            estimates = {}
            if direct is not None:
                estimates["cnn"] = dict(zip(("vx", "vy"), direct))
            v = obj.get("tracking_velocity_xy")
            if len(items) >= 2 and v is not None:
                estimates["track"] = dict(zip(("vx", "vy"), v))
            for n in (4, 8):
                if len(items) < n:
                    continue
                d = derivative(items[-n:])
                estimates["fit" + str(n)] = dict(zip(("vx", "vy"), d["fit"].tolist()))
                estimates["difference"] = dict(
                    vx=float(d["difference"][0]),
                    vy=float(d["difference"][1]),
                    ax=float(d["acceleration"][0]),
                    ay=float(d["acceleration"][1]),
                )
            features = []
            for time, pos, _, _, v, conf in items:
                features.append(
                    [
                        *(pos - xy) / p.velocity_reference,
                        (time - timestamp) * p.hz / 16,
                        radius / p.width,
                        k / max(1, len(p.type_ids) - 1),
                        conf,
                        *(
                            np.asarray(v if v is not None else (0.0, 0.0))
                            / p.velocity_reference
                        ),
                        float(v is not None),
                    ]
                )
            chips = np.stack([a[3] for a in items]) if image else None
            out.append(
                Observed(
                    np.asarray(features, dtype=np.float32),
                    chips,
                    estimates,
                    orientation,
                )
            )
        self.last = keep
        return out


class MotionHead(nn.Module):
    """Shared frame encoder plus fixed causal history of actual time deltas."""

    def __init__(self, settings):
        super().__init__()
        self.length = settings["history"]
        width = settings["width"]
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 12, 3, 2, 1),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.Conv2d(12, 24, 3, 2, 1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(32 * (settings["patch"] // 8) ** 2, width),
            nn.SiLU(),
        )
        self.direction = nn.Linear(width, 2)
        self.temporal = nn.Sequential(
            nn.Linear((width + 9) * self.length, 128),
            nn.SiLU(),
            nn.Linear(128, 6 if settings["acceleration"] else 3),
        )

    def forward(self, patches, features):
        if features.shape[1:] != (self.length, 9):
            raise ValueError("motion window")
        # The MPS convolution backward kernel expects NCHW-contiguous
        # patches. A permuted NHWC view passes forward but fails at backward.
        x = patches.flatten(0, 1).permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1.0
        z = self.cnn(x).reshape(len(features), self.length, -1)
        y = self.temporal(torch.cat([z, features], -1).flatten(1))
        return self.direction(z[:, -1].contiguous()), y


def masked_loss(prediction, angles, targets, valid, settings):
    """Mask both operands before arithmetic, including invalid NaNs."""
    vectors, values = prediction
    ok = valid[:, 2:3]
    theta = torch.where(ok, angles, 0.0)
    unit = torch.cat([torch.sin(theta), torch.cos(theta)], -1)
    norm = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    error = (
        1.0
        - (F.normalize(vectors, dim=-1) * unit).sum(-1, keepdim=True)
        + settings["norm_weight"] * (norm - 1.0).square()
    )
    angular = error.masked_fill(~ok, 0).sum() / ok.sum().clamp(min=1)
    flags = torch.cat([valid[:, :2], valid[:, 3:]], -1)[
        :, : values.shape[1]
    ].contiguous()
    clean = torch.where(flags, targets[:, : values.shape[1]].contiguous(), 0.0)
    errors = F.smooth_l1_loss(values, clean, reduction="none", beta=settings["huber"])
    loss = errors.masked_fill(~flags, 0.0).sum(0) / flags.sum(0).clamp(min=1)
    return angular + loss.sum(), torch.cat([angular.view(1), loss])


@torch.inference_mode()
def infer(model, s, observations, device):
    selected = [
        o for o in observations if o.chips is not None and len(o.chips) == s["history"]
    ]
    if not selected:
        return
    x = torch.from_numpy(np.stack([o.chips for o in selected])).to(device)
    g = torch.from_numpy(np.stack([o.features for o in selected])).to(device)
    direction, values = model(x, g)
    direction, values = direction.cpu().numpy(), values.cpu().numpy()
    if not np.isfinite(values).all() or not np.isfinite(direction).all():
        raise FloatingPointError("invalid motion predictions")
    for o, vec, y in zip(selected, direction, values, strict=True):
        v = {
            k: float(a * b)
            for k, a, b in zip(
                ("vx", "vy", "omega", "ax", "ay", "alpha"), y, s["scales"]
            )
        }
        if o.orientation and np.linalg.norm(vec) >= s["min_vector"]:
            v["theta"] = float(np.arctan2(vec[0], vec[1]))
        else:
            v.pop("omega", None)
            v.pop("alpha", None)
        o.estimates["direct"] = v
