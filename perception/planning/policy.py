"""Torch / NumPy only. No environment, search or training imports in the actor."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

SCHEMA = "public-drop-bins-v1"
WEB_VERSION = "classic-public-512-v1"
WEB_FEATURES = {"surface": 17, "neighbors": 32}
STUDY_FEATURES = WEB_FEATURES | {"flanks": 32, "profile": 17}
EDGE_ENCODERS = ("edge_transformer", "edge_no_gap", "edge_control")


@dataclass(frozen=True)
class PolicySpec:
    profile_id: str
    config_hash: str
    actions: int
    types: int
    spawnable: int
    cap: int
    width: float
    height: float
    velocity_reference: float
    radii: tuple
    epsilon: float
    hz: int
    hidden: int = 128
    head: str = "flat"
    version: str = SCHEMA
    x_bounds: tuple = ()
    hold_ticks: int = 0

    def __post_init__(self):
        object.__setattr__(self, "radii", tuple(self.radii))
        object.__setattr__(self, "x_bounds", tuple(self.x_bounds))
        if self.version == WEB_VERSION:
            if (
                self.actions != 512
                or len(self.x_bounds) != 2
                or not 0 <= self.x_bounds[0] < self.x_bounds[1] <= self.width
                or type(self.hold_ticks) is not int
                or not 0 <= self.hold_ticks <= self.hz
                or self.head not in WEB_FEATURES
            ):
                raise ValueError("invalid web action contract")
        elif (
            self.version != SCHEMA
            or self.x_bounds
            or self.hold_ticks
            or self.head in WEB_FEATURES
        ):
            raise ValueError("unexpected action contract")
        if (
            len(self.radii) != self.types
            or not 2 <= self.actions <= 512
            or not 0 < self.spawnable <= self.types
            or not 1 <= self.cap <= 512
            or self.head not in ("flat", "query", *WEB_FEATURES)
            or self.hidden not in (64, 128, 192)
            or not all(
                np.isfinite(x) and x > 0
                for x in (
                    *self.radii,
                    self.width,
                    self.height,
                    self.velocity_reference,
                    self.hz,
                )
            )
            or self.epsilon < 0
            or 2 * (max(self.radii[: self.spawnable]) + self.epsilon) >= self.width
        ):
            raise ValueError("invalid public action profile")

    @property
    def features(self):
        return self.types + 4

    @property
    def globals(self):
        return 2 * self.spawnable + 3

    def x(self, kind, action):
        if kind not in range(self.spawnable) or action not in range(self.actions):
            raise ValueError("out of range")
        if self.x_bounds:
            lo, hi = self.x_bounds
            return lo + (hi - lo) * (action / (self.actions - 1))
        low = self.radii[kind] + self.epsilon
        return low + (self.width - 2 * low) * (action / (self.actions - 1))


V2 = "classic-visible-v2"


@dataclass(frozen=True)
class StudySpec(PolicySpec):
    """V1 dictionaries stay unmodified. Only V2 stores these extra fields."""

    wait_ticks: tuple = ()
    max_waits: int = 2
    encoder: str = "existing"
    feature_set: str = "F1"
    strategy: str = "S0"
    heads: int = 4
    layers: int = 2
    ffn: int = 128
    knn: int = 8
    query_chunk: int = 128
    contact_gap: float = 0.06
    danger_line: float = 7.979
    auxiliary: str = "H0"
    value_context: str = "pooled"

    def __post_init__(self):
        for k in ("radii", "x_bounds", "wait_ticks"):
            object.__setattr__(self, k, tuple(getattr(self, k)))
        if (
            self.version != V2
            or self.actions != 512 + len(self.wait_ticks)
            or self.wait_ticks not in ((), (3, 5, 13, 25, 50))
            or type(self.hold_ticks) is not int
            or self.hold_ticks not in ((0,) if self.wait_ticks else (16, 50))
            or self.hz != 50
            or self.max_waits != 2
        ):
            raise ValueError("invalid interval decoder")
        if (
            self.encoder
            not in ("existing", "deepsets", "transformer", "gnn", *EDGE_ENCODERS)
            or self.feature_set not in ("F0", "F1", "F2", "F3", "F4")
            or self.strategy
            not in ("S0", "S1", "S2", "S3", "S4", "spatial_v0_1", "spatial_control")
            or (self.strategy.startswith("spatial_") and self.encoder != "existing")
            or self.auxiliary not in ("H0", "H1", "H2", "H3")
            or self.value_context not in ("pooled", "surface")
            or (
                self.value_context == "surface"
                and (self.encoder != "existing" or self.head not in STUDY_FEATURES)
            )
        ):
            raise ValueError("unrecognized public features")
        if (
            (
                self.encoder == "existing"
                and self.head not in (*STUDY_FEATURES, "pooled")
            )
            or (
                self.encoder != "existing"
                and self.head
                not in ("pooled", "action_query", "surface", "surface_query")
            )
            or (
                self.head in ("action_query", "surface_query")
                and self.encoder != "transformer"
            )
        ):
            raise ValueError("incompatible policy head")
        if (
            self.heads not in (1, 2, 4, 8)
            or self.hidden % self.heads
            or not 1 <= self.layers <= 4
            or not 1 <= self.knn <= 128
            or not 1 <= self.query_chunk <= self.actions
            or not 32 <= self.ffn <= 512
            or not 0 < self.danger_line <= self.height
            or not 0 <= self.contact_gap < 1
        ):
            raise ValueError("invalid study dimensions")
        # Reuse the original strict public geometry and model validation.
        self.original()

    def original(self):
        args = {k: getattr(self, k) for k in PolicySpec.__dataclass_fields__}
        args.update(version=WEB_VERSION, head="surface", actions=512, hold_ticks=16)
        return PolicySpec(**args)

    def x(self, kind, action):
        if kind not in range(self.spawnable) or action not in range(512):
            raise ValueError("drop bin required")
        low, high = self.x_bounds
        return low + (high - low) * (action / 511)


def spec_from_dict(data):
    return (StudySpec if data.get("version") == V2 else PolicySpec)(**data)


def pack(ob, *, estimated=False, observable=False):
    """Convert public GT or calibrated perception tensors to the identical actor inputs."""
    mask = np.asarray(ob["object_mask"], bool)
    objects = np.asarray(ob["objects"], np.float32)
    g = np.asarray(ob["global_features" if estimated else "global"], np.float32)
    valid = np.asarray(
        ob.get("feature_valid", np.broadcast_to(mask[..., None], objects.shape)), bool
    )
    gv = np.asarray(ob.get("global_valid", np.ones_like(g, bool)), bool).copy()
    conf = np.asarray(ob.get("confidence", mask), np.float32)
    # Deployable baseline omits private timers even in GT evaluations.
    gv[..., -1] = False
    d = np.zeros(mask.shape[:-1], np.float32)
    dv = np.zeros_like(d, bool)
    actions = np.asarray(ob["action_mask"], bool)
    if observable:
        actions = np.broadcast_to(
            ((g[..., -2] > 0.5) & gv[..., -2])[..., None], actions.shape
        ).copy()
    elif estimated:
        actions = actions & np.asarray(ob["action_valid"], bool)
    return dict(
        objects=objects,
        object_mask=mask,
        feature_valid=valid,
        confidence=conf,
        globals=g,
        global_valid=gv,
        danger=d,
        danger_valid=dv,
        action_mask=actions,
    )


def tensor_inputs(batch, device="cpu", trim=True):
    obj = batch["objects"]
    if obj.ndim != 3:
        raise ValueError("expected batched objects")
    x = batch
    if trim:
        # Find the last occupied column. Do not assume contiguous detection slots.
        nonempty = np.flatnonzero(batch["object_mask"].any(0))
        cap = int(nonempty[-1]) + 1 if nonempty.size else 1
        x = {
            k: (
                v[:, :cap]
                if k
                in (
                    "objects",
                    "object_mask",
                    "feature_valid",
                    "confidence",
                    "motion",
                    "motion_valid",
                    "spatial_objects",
                )
                else v
            )
            for k, v in batch.items()
        }
    return {
        k: torch.as_tensor(np.ascontiguousarray(v), device=device) for k, v in x.items()
    }


def distribution(logits, legal, check=True):
    if logits.shape != legal.shape or legal.dtype != torch.bool:
        raise ValueError("action shape")
    if check and (
        not legal.any(-1).all().item() or not torch.isfinite(logits).all().item()
    ):
        raise ValueError("no legal action or nonfinite logits")
    z = logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
    lp = torch.log_softmax(z, -1)
    p = lp.exp().masked_fill(~legal, 0.0)
    ent = -(p * lp.masked_fill(~legal, 0.0)).sum(-1)
    return p, lp, ent


class Actor(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        h = spec.hidden
        if isinstance(spec, StudySpec) and spec.encoder != "existing":
            from .set_network import SetController, SetEncoder

            if spec.head == "surface":
                self.set_encoder = SetEncoder(spec)
            else:
                self.controller = SetController(spec)
                if spec.head != "surface_query":
                    return
        else:
            self._init_existing(spec)
        if spec.head in ("flat", "pooled"):
            if spec.head == "pooled":
                self.register_buffer("radii", torch.tensor(spec.radii) / spec.width)
            self.actor = nn.Linear(h, spec.actions)
        else:
            # Per-bin queries attend to nearby visible tokens. The tensors contain
            # relative position and token identity only. No dynamics or lookahead.
            self.register_buffer(
                "points",
                torch.tensor(
                    [
                        [
                            spec.x(k, a) / spec.width
                            for a in range(
                                512 if isinstance(spec, StudySpec) else spec.actions
                            )
                        ]
                        for k in range(spec.spawnable)
                    ]
                ),
            )
            self.register_buffer("radii", torch.tensor(spec.radii) / spec.width)
            if spec.head == "surface_query":
                # The direct Action Query control and its critic start unchanged.
                # The additive projection is trainable from the first minibatch.
                with torch.random.fork_rng(devices=[]):
                    self.spatial = nn.Linear(STUDY_FEATURES["surface"], h, bias=False)
                nn.init.zeros_(self.spatial.weight)
                return
            if spec.head in STUDY_FEATURES:
                self.context = nn.Linear(h, 32)
                self.spatial = nn.Linear(STUDY_FEATURES[spec.head], 32)
                if spec.head == "profile":
                    from .contours import ProfileLayer

                    self.comparison = ProfileLayer(spec)
                self.actor = nn.Sequential(
                    nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1)
                )
            else:
                self.actor = nn.Sequential(
                    nn.Linear(h + 10, 64), nn.GELU(), nn.Linear(64, 1)
                )
        last = self.actor if isinstance(self.actor, nn.Linear) else self.actor[-1]
        nn.init.normal_(last.weight, std=0.01)
        nn.init.zeros_(last.bias)
        if spec.head != "pooled" and getattr(spec, "wait_ticks", ()):
            self.wait = nn.Linear(h, len(spec.wait_ticks))
            nn.init.normal_(self.wait.weight, std=0.01)
            nn.init.zeros_(self.wait.bias)

    def _init_existing(self, spec):
        h = spec.hidden
        extra = 0
        if isinstance(spec, StudySpec):
            from .token_features import feature_width

            extra = feature_width(spec)
        self.object_encoder = nn.Sequential(
            nn.Linear(spec.features * 2 + 1 + extra, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
        )
        self.spatial_features = getattr(spec, "strategy", "").startswith("spatial_")
        self.global_encoder = nn.Sequential(
            nn.Linear(spec.globals * 2 + 2 + (6 if self.spatial_features else 0), h),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(4 * h, 2 * h),
            nn.LayerNorm(2 * h),
            nn.GELU(),
            nn.Linear(2 * h, h),
            nn.GELU(),
        )

    def encode(self, b):
        if hasattr(self, "set_encoder"):
            return self.set_encoder.encode(b)[0]
        m = b["object_mask"]
        v = b["feature_valid"] & m.unsqueeze(-1)
        x = torch.where(v, b["objects"], 0.0)
        conf = torch.where(m, b["confidence"], 0.0)
        fields = [x, v.float(), conf.unsqueeze(-1)]
        if isinstance(self.spec, StudySpec):
            from .token_features import features

            fields.extend(features(b, x, v, self.spec, self.radii))
        emb = self.object_encoder(torch.cat(fields, dim=-1))
        count = m.float().sum(1, keepdim=True)
        total = (emb * m.unsqueeze(-1)).sum(1)
        avg = total / count.clamp_min(1.0)
        peak = emb.masked_fill(~m.unsqueeze(-1), -1.0e6).amax(1)
        peak = torch.where(count > 0, peak, 0.0)
        gv = b["global_valid"]
        if self.spec.version in (WEB_VERSION, V2):
            # Training uses the previous drop coordinate. The browser recentres
            # the pointer between drops. Neither should inform the web actor.
            gv = gv.clone()
            gv[:, -3] = False
        g = torch.where(gv, b["globals"], 0.0)
        dv = b["danger_valid"]
        d = torch.where(dv, b["danger"], 0.0)
        fields = [g, gv.float(), d[:, None], dv[:, None].float()]
        if self.spatial_features:
            fields.append(b["spatial_globals"])
        glob = self.global_encoder(torch.cat(fields, -1))
        return self.fuse(torch.cat((total / 8.0, avg, peak, glob), -1))

    def surface_features(self, b):
        # Evaluate all 512 coordinates simultaneously with shared weights. The
        # action queries describe the visible silhouette, never a simulated step.
        s = self.spec.spawnable
        g = torch.where(b["global_valid"], b["globals"], 0.0)
        curr = g[:, :s]
        x = torch.where(
            b["feature_valid"] & b["object_mask"].unsqueeze(-1), b["objects"], 0.0
        )
        ok = b["object_mask"] & b["feature_valid"][:, :, :2].all(-1)
        pos = self.points[0][None, :].expand(x.shape[0], -1)
        radius = x[:, :, 4:] @ self.radii
        valid = ok[:, None, :] & (radius[:, None, :] > 0)
        size = (curr @ self.radii[:s])[:, None]
        scale = (size[:, :, None] + radius[:, None, :]).clamp_min(1e-4)
        dx = (pos[:, :, None] - x[:, None, :, 0]) / scale
        gap = dx.abs()
        active = valid & (gap < 1.0)
        same = (x[:, :, 4 : 4 + s] * curr[:, None, :]).sum(-1)[:, None, :]
        nxt = (x[:, :, 4 : 4 + s] * g[:, None, s : 2 * s]).sum(-1)[:, None, :]
        aspect = self.spec.width / self.spec.height
        contour = (
            x[:, None, :, 1]
            + (1.0 - dx.square()).clamp_min(0.0).sqrt() * scale * aspect
        )
        contour = torch.where(active, contour, 0.0)
        peak = contour.amax(-1)
        exposed = (active & (contour >= peak[:, :, None] - 1e-5)).float()
        near = torch.where(valid, (1.0 - gap).clamp_min(0.0), 0.0)
        matches = (exposed * same).amax(-1)
        target = (contour * same).amax(-1)
        others = (contour * (1.0 - same)).amax(-1)
        margin = torch.minimum(pos, 1.0 - pos) - size
        basic = torch.stack(
            (
                pos,
                1.0 - pos,
                margin,
                margin.abs().clamp_max(0.12) * 8.0,
                size.expand_as(pos),
                peak,
                peak.square(),
                target,
                (target - others).clamp(-0.3, 0.3) * 3.0,
                matches,
                (exposed * nxt).amax(-1),
                (near * same).amax(-1),
                (near * nxt).amax(-1),
                (near * exposed).amax(-1),
                (radius[:, None, :] * exposed).amax(-1) * 4.0,
                (near * same * exposed).amax(-1),
                (contour * nxt).amax(-1),
            ),
            dim=-1,
        )

        if self.spec.head in ("surface", "profile", "surface_query"):
            return basic
        if self.spec.head == "flanks":
            from .contours import flank_features

            return torch.cat(
                (
                    basic,
                    flank_features(
                        self.spec, basic, x, curr, size, active, dx, contour, exposed
                    ),
                ),
                -1,
            )
        extra = self.neighbor_features(
            b, x, curr, valid, scale, dx, radius, same, nxt, peak, exposed
        )
        return torch.cat((basic, extra), dim=-1)

    def neighbor_features(
        self, b, x, curr, valid, scale, dx, radius, same, nxt, peak, exposed
    ):
        """Relative sizes and distances between currently visible fruits.

        A directed edge links a fruit to a nearby fruit one tier larger. Long
        gaps have weight zero. No search, collision step or hidden object ID
        is available here.
        """
        aspect = self.spec.width / self.spec.height
        visible = valid.transpose(1, 2)
        kinds = torch.where(visible, x[:, :, 4:], 0.0)
        centers = torch.where(visible, x[:, :, :2], 0.0)
        radii = torch.where(valid[:, 0], radius, 0.0)
        xy = centers[:, :, None, :] - centers[:, None, :, :]
        distance = (xy[..., 0].square() + (xy[..., 1] / aspect).square()).sqrt()
        span = (radii[:, :, None] + radii[:, None, :]).clamp_min(1e-4)
        links = (kinds[:, :, :-1] @ kinds[:, :, 1:].transpose(1, 2)) * (
            3.0 - 2.0 * distance / span
        ).clamp(0, 1)
        one = links.amax(-1)[:, None, :]
        two = (links * one).amax(-1)[:, None, :]
        pad = self.spec.types - self.spec.spawnable
        current = torch.nn.functional.pad(curr, (0, pad))[:, None, :]
        higher = (kinds[:, :, 1:] * current[:, :, :-1]).sum(-1)[:, None, :]
        second = (kinds[:, :, 2:] * current[:, :, :-2]).sum(-1)[:, None, :]
        lower = (kinds[:, :, :-1] * current[:, :, 1:]).sum(-1)[:, None, :]
        dy = (peak[:, :, None] - centers[:, None, :, 1]) / (scale * aspect)
        adjacent = torch.where(
            valid, (3.0 - 2.0 * (dx.square() + dy.square()).sqrt()).clamp(0, 1), 0.0
        )
        confidence = torch.where(valid[:, 0], b["confidence"], 0.0)[:, None, :]
        neighbors = [
            (exposed * same * one).amax(-1),
            (exposed * same * two).amax(-1),
            (exposed * nxt * one).amax(-1),
            (exposed * higher).amax(-1),
            (exposed * lower).amax(-1),
            (adjacent * same).amax(-1),
            (adjacent * higher).amax(-1),
            (adjacent * second).amax(-1),
            (adjacent * lower).amax(-1),
            (adjacent * nxt).amax(-1),
            (exposed * confidence).amax(-1),
        ]
        # Height differences in both directions at two distances. Clamp at
        # the walls and never wrap a left-edge observation to the right edge.
        low, high = self.spec.x_bounds
        for offset in (0.42, 0.84):
            steps = min(
                self.spec.actions - 1,
                max(1, round(offset * (self.spec.actions - 1) / (high - low))),
            )
            left = torch.cat((peak[:, :1].expand(-1, steps), peak[:, :-steps]), dim=1)
            right = torch.cat((peak[:, steps:], peak[:, -1:].expand(-1, steps)), dim=1)
            neighbors.append(((peak - torch.minimum(left, right)) * 5.0).clamp(-1, 1))
            neighbors.append(((peak - torch.maximum(left, right)) * 5.0).clamp(-1, 1))
        return torch.stack(neighbors, dim=-1)

    def surface_scores(self, query, h):
        z = self.spatial(query) + self.context(h)[:, None, :]
        if self.spec.head == "profile":
            z = self.comparison(z)
        logits = self.actor(z).squeeze(-1)
        if getattr(self.spec, "wait_ticks", ()):
            logits = torch.cat((logits, self.wait(h)), -1)
        return logits

    def logits(self, b, h):
        if self.spec.head in ("flat", "pooled"):
            return self.actor(h)
        if self.spec.head in STUDY_FEATURES:
            return self.surface_scores(self.surface_features(b), h)
        s = self.spec.spawnable
        g = torch.where(b["global_valid"], b["globals"], 0.0)
        curr = g[:, :s]
        pos = curr @ self.points
        x = torch.where(b["feature_valid"], b["objects"], 0.0)
        ok = b["object_mask"][:, None, :]
        radius = x[:, :, 4:] @ self.radii
        distance = (pos[:, :, None] - x[:, None, :, 0]).abs()
        scale = radius[:, None, :] + (curr @ self.radii[:s])[:, None, None]
        rel = distance / scale.clamp_min(0.001)
        same = (x[:, :, 4 : 4 + s] * curr[:, None, :]).sum(-1)
        nxt = (x[:, :, 4 : 4 + s] * g[:, None, s : 2 * s]).sum(-1)
        height = x[:, None, :, 1] + radius[:, None, :] * (
            self.spec.width / self.spec.height
        )

        def maxobj(u):
            return torch.where(ok, u, 0.0).amax(-1)

        nearness = (1.0 - rel).clamp_min(0.0)
        above = (rel < 1.0).float()
        tops = maxobj(above * height)
        related = maxobj(above * height * same[:, None, :])
        query = torch.stack(
            [
                pos,
                1.0 - pos,
                tops,
                related,
                related - tops,
                maxobj(nearness * same[:, None, :]),
                maxobj(nearness * nxt[:, None, :]),
                maxobj(nearness * height),
                maxobj(above * radius[:, None, :]),
                maxobj(
                    above
                    * same[:, None, :]
                    * (height >= tops[:, :, None] - 0.0001).float()
                ),
            ],
            -1,
        )
        return self.actor(
            torch.cat((h[:, None, :].expand(-1, self.spec.actions, -1), query), -1)
        ).squeeze(-1)

    def _query_outputs(self, b, queries=None, *, explain=False, chunk=None):
        if self.spec.head == "surface_query":
            features = self.surface_features(b) if queries is None else queries
            if features.shape != (
                len(b["globals"]),
                self.points.shape[-1],
                self.spatial.in_features,
            ):
                raise ValueError("cached spatial feature shape")
            extra = self.spatial(features)
            if self.spec.wait_ticks:
                extra = nn.functional.pad(extra, (0, 0, 0, len(self.spec.wait_ticks)))
            return self.controller(b, explain, chunk, spatial=extra)
        if queries is not None:
            raise ValueError("unexpected geometry cache")
        return self.controller(b, explain, chunk)

    def forward(self, b):
        if hasattr(self, "controller"):
            return self._query_outputs(b)[0]
        return self.logits(b, self.encode(b))


class ActorCritic(Actor):
    def __init__(self, spec):
        super().__init__(spec)
        self.profile_value = getattr(spec, "value_context", "pooled") == "surface"
        if self.profile_value:
            from .contours import ProfileValue

            self.critic = ProfileValue(spec.hidden)
        else:
            self.critic = nn.Linear(spec.hidden, 1)
        if getattr(spec, "auxiliary", "H0") != "H0":
            self.auxiliary = nn.Linear(spec.hidden, 2)

    def forward(self, b, *, queries=None, labels=False):
        h = None if hasattr(self, "controller") else self.encode(b)
        if self.profile_value and queries is None:
            queries = self.surface_features(b)
        # Only a learner can reuse geometry. A deployed actor always recomputes
        # it from the current observation, even for untrusted input dictionaries.
        if h is None:
            logits, h = self._query_outputs(b, queries)
        elif queries is None:
            logits = self.logits(b, h)
        else:
            if not self.spec.x_bounds or queries.shape != (
                len(h),
                self.points.shape[-1],
                self.spatial.in_features,
            ):
                raise ValueError("cached spatial feature shape")
            logits = self.surface_scores(queries, h)
        value = (
            self.critic(h, queries, b["action_mask"])
            if self.profile_value
            else self.critic(h)
        )
        result = (logits, value.squeeze(-1))
        return (*result, self.auxiliary(h)) if labels else result


def load_actor(path, expected_sha256, device="cpu"):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("actor hash mismatch")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state["format"] != "actor-only-v1":
        raise ValueError("actor format")
    net = Actor(spec_from_dict(state["spec"]))
    net.load_state_dict(state["model"], strict=True)
    if not all(torch.isfinite(a).all() for a in net.parameters()):
        raise ValueError("nonfinite weights")
    return net.to(device).eval()
