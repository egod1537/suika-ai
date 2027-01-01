"""Permutation-equivariant object sets with a global token or a sparse neighbourhood."""

import torch
from torch import nn

from .policy import EDGE_ENCODERS
from .token_features import feature_width, features, relations


class Attention(nn.Module):
    def __init__(self, h, heads):
        super().__init__()
        self.q, self.k, self.v, self.out = (nn.Linear(h, h) for _ in range(4))
        self.heads = heads
        self.d = h // heads

    def project(self, layer, x):
        return (
            layer(x).reshape(x.shape[0], x.shape[1], self.heads, self.d).transpose(1, 2)
        )

    def forward(self, query, key, legal, explain=False, *, bias=None):
        q = self.project(self.q, query)
        k = self.project(self.k, key)
        v = self.project(self.v, key)
        scores = (q @ k.transpose(-2, -1)) * (self.d**-0.5)
        if bias is not None:
            if bias.shape != scores.shape:
                raise ValueError("relation logits must match every head and pair")
            scores = scores + bias
        weights = scores.masked_fill(~legal[:, None, None, :], -1.0e6).softmax(-1)
        if explain:
            return weights.mean(1)
        return self.out((weights @ v).transpose(1, 2).reshape(query.shape))


class Layer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        h = spec.hidden
        self.norm = nn.LayerNorm(h)
        self.ff = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, spec.ffn), nn.GELU(), nn.Linear(spec.ffn, h)
        )
        self.attention = Attention(h, spec.heads)

    def forward(self, x, mask, *, bias=None):
        z = self.norm(x)
        x = x + self.attention(z, z, mask, bias=bias)
        return x + self.ff(x)


def edge_features(b, x, valid, spec, radii):
    """Every directed pair of known fruit. All lengths use the board width."""
    if spec.encoder not in EDGE_ENCODERS:
        raise ValueError("expected an edge attention configuration")
    types = x[..., 4 : 4 + spec.types]
    known = valid[..., 4 : 4 + spec.types].all(-1) & (types.sum(-1) > 0.5)
    dx, dy, d, gap, mask, _, same, _, _ = relations(b, x, valid, spec, types @ radii)
    mask = mask & known[:, :, None] & known[:, None, :]
    if spec.encoder == "edge_no_gap":
        gap = torch.zeros_like(gap)
    values = torch.stack((dx, dy, d, gap, same.float()), -1)
    if spec.encoder == "edge_control":
        values = torch.zeros_like(values)
    return torch.where(mask[..., None], values, 0.0), mask


class EdgeBias(nn.Module):
    """Learned additive per-head logits. The global token and diagonals get zero."""

    def __init__(self, heads):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, heads))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, edges, mask):
        scores = self.net(edges).masked_fill(~mask[..., None], 0.0)
        return nn.functional.pad(scores.permute(0, 3, 1, 2), (1, 0, 1, 0))


class GraphLayer(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(9, 16), nn.GELU(), nn.Linear(16, 1))
        self.project = nn.Linear(h, h)
        self.update = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Linear(h, h))
        self.norm = nn.LayerNorm(h)

    def forward(self, x, edge, mask):
        # Weighted message passing, exactly zero for an isolated node.
        w = self.edge(edge).squeeze(-1).sigmoid() * mask
        neighbors = (w @ self.project(x)) / w.sum(-1, keepdim=True).clamp_min(1.0)
        return self.norm(x + self.update(torch.cat([x, neighbors], -1)))


def graph(b, x, v, spec, radii):
    dx, dy, d, gap, valid, near, same, support, block = relations(
        b, x, v, spec, x[..., 4:] @ radii
    )
    limit = min(spec.knn, d.shape[-1])
    # Include distance ties rather than depending on storage order at the cutoff.
    threshold = torch.topk(
        torch.where(valid, d, 1.0e5), limit, largest=False
    ).values.amax(-1, keepdim=True)
    mask = valid & (d <= threshold + 1.0e-6)
    edge = torch.stack(
        [
            dx,
            dy,
            d,
            gap,
            same.float(),
            near.float(),
            support.float(),
            block.float(),
            valid.float(),
        ],
        -1,
    )
    return edge, mask


class SetEncoder(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        h = spec.hidden
        self.register_buffer("radii", torch.tensor(spec.radii) / spec.width)
        self.objects = nn.Sequential(
            nn.Linear(2 * spec.features + 1 + feature_width(spec), h),
            nn.GELU(),
            nn.Linear(h, h),
        )
        self.context = nn.Sequential(
            nn.Linear(2 * spec.globals, h), nn.GELU(), nn.Linear(h, h)
        )
        if spec.encoder in ("transformer", *EDGE_ENCODERS):
            self.layers = nn.ModuleList([Layer(spec) for _ in range(spec.layers)])
            if spec.encoder in EDGE_ENCODERS:
                # Preserve initialization of every shared encoder, actor and critic weight.
                with torch.random.fork_rng(devices=[]):
                    self.edge_bias = nn.ModuleList(
                        [EdgeBias(spec.heads) for _ in self.layers]
                    )
        elif spec.encoder == "gnn":
            self.layers = nn.ModuleList([GraphLayer(h) for _ in range(spec.layers)])
        self.fuse = nn.Sequential(
            nn.Linear(3 * h, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, h), nn.GELU()
        )

    def encode(self, b):
        mask = b["object_mask"]
        v = b["feature_valid"] & mask[..., None]
        x = torch.where(v, b["objects"], 0.0)
        conf = torch.where(mask, b["confidence"], 0.0)
        tokens = self.objects(
            torch.cat(
                [
                    x,
                    v.float(),
                    conf[..., None],
                    *features(b, x, v, self.spec, self.radii),
                ],
                -1,
            )
        )
        glob = torch.where(b["global_valid"], b["globals"], 0.0)
        ctx = self.context(torch.cat([glob, b["global_valid"].float()], -1))
        full = torch.cat([torch.ones_like(mask[:, :1]), mask], -1)
        if self.spec.encoder in ("transformer", *EDGE_ENCODERS):
            seq = torch.cat([ctx[:, None, :], tokens], 1)
            pair = (
                edge_features(b, x, v, self.spec, self.radii)
                if hasattr(self, "edge_bias")
                else None
            )
            for i, layer in enumerate(self.layers):
                bias = self.edge_bias[i](*pair) if pair is not None else None
                seq = layer(seq, full, bias=bias)
            ctx, tokens = seq[:, 0], seq[:, 1:]
        elif self.spec.encoder == "gnn":
            edge, active = graph(b, x, v, self.spec, self.radii)
            for layer in self.layers:
                tokens = layer(tokens, edge, active)
        count = mask.float().sum(1, keepdim=True)
        mean = (tokens * mask[..., None]).sum(1) / count.clamp_min(1.0)
        peak = tokens.masked_fill(~mask[..., None], -1.0e6).amax(1)
        z = self.fuse(torch.cat([ctx, mean, torch.where(count > 0, peak, 0.0)], -1))
        return z, torch.cat([ctx[:, None, :], tokens], 1), full, glob


class SetController(SetEncoder):
    def __init__(self, spec):
        super().__init__(spec)
        h = spec.hidden
        if spec.head == "pooled":
            self.logits = nn.Linear(h, spec.actions)
        else:
            self.project = nn.Linear(h + spec.spawnable + 4, h)
            self.cross = Attention(h, spec.heads)
            self.score = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, 1))
            q = [[spec.x(0, a) / spec.width, 1.0, 0.0, 0.0] for a in range(512)] + [
                [0.0, 0.0, 1.0, n / spec.hz] for n in spec.wait_ticks
            ]
            self.register_buffer("queries", torch.tensor(q))
        end = self.logits if spec.head == "pooled" else self.score[-1]
        nn.init.normal_(end.weight, std=0.01)
        nn.init.zeros_(end.bias)

    def forward(self, b, explain=False, chunk=None, *, spatial=None):
        if (spatial is not None) != (self.spec.head == "surface_query"):
            raise ValueError("inconsistent action query features")
        h, kv, mask, g = self.encode(b)
        if self.spec.head == "pooled":
            if explain:
                raise ValueError("no action cross-attention")
            return self.logits(h), h
        context = torch.cat([h, g[:, : self.spec.spawnable]], -1)
        result = []
        step = chunk or self.spec.query_chunk
        for start in range(0, len(self.queries), step):
            q = self.queries[start : start + step]
            query = self.project(
                torch.cat(
                    [
                        context[:, None, :].expand(-1, len(q), -1),
                        q[None].expand(len(h), -1, -1),
                    ],
                    -1,
                )
            )
            if spatial is not None:
                query = query + spatial[:, start : start + len(q)]
            out = self.cross(query, kv, mask, explain)
            result.append(
                out if explain else self.score(torch.cat([query, out], -1)).squeeze(-1)
            )
        return torch.cat(result, 1), h
