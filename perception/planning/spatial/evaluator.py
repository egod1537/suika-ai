"""Reference geometry and diagnostic overlay data, without simulator dependencies."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .config import FEATURES, NAMES, StrategyConfig
from .observation import SpatialObservation

DEFAULT = StrategyConfig()


@dataclass(frozen=True)
class StrategyResult:
    total: float
    features: dict
    per_object: tuple
    pair_edges: tuple
    ladder_path: tuple
    ray_profile: tuple
    applicability: dict
    validity: dict
    timing: dict
    diagnostics: dict


def rays(obs, xy, radius, cfg):
    width, height = obs.width, obs.height
    queries = {obs.radii[0]}
    for kind in (obs.current_kind, obs.next_kind):
        if kind is not None:
            queries.add(obs.radii[kind])
    exposure = np.zeros(len(xy))
    profiles = []
    for q in sorted(queries):
        x = np.linspace(q, width - q, cfg.ray_samples)
        legal = np.ones(len(x), bool)
        if obs.drop_bounds is not None:
            lo, hi = obs.drop_bounds
            legal = (x >= lo - obs.board_left) & (x <= hi - obs.board_left)
        d = (q + radius[:, None]) ** 2 - (xy[:, 0, None] - x) ** 2
        reachable = (d > 1e-12) & legal
        y = np.where(reachable, xy[:, 1, None] + np.sqrt(d.clip(min=0)), -np.inf)
        b = y.max(axis=0, initial=q)
        # Credit every tied first hit. Denominator only includes hittable columns.
        hits = reachable & (y >= b - 1e-9)
        exposure += hits.sum(1) / np.maximum(1, reachable.sum(1))
        profiles.append(
            dict(
                radius=q,
                x=x.tolist(),
                height=b.tolist(),
                legal=legal.tolist(),
                depth=float((((height - b) / height).clip(0, 1) * legal).mean()),
                width=float(((b <= 0.75 * height) & legal).mean()),
                legal_fraction=float(legal.mean()),
            )
        )
    return profiles, exposure / len(queries)


def blockers(xy, r, src, dst, fraction, obs, tol):
    """Count intersections with swept disks, without materializing N^3 at once."""
    out = np.empty(len(src), int)
    indices = np.arange(len(xy))
    for lo in range(0, len(src), 512):
        ix = slice(lo, lo + 512)
        i, j = src[ix], dst[ix]
        a = xy[i]
        step = (xy[j] - a) * fraction[ix, None]
        b = a + step
        outside = (
            (np.minimum(a[:, 0], b[:, 0]) < r[i] - tol)
            | (np.maximum(a[:, 0], b[:, 0]) > obs.width - r[i] + tol)
            | (np.minimum(a[:, 1], b[:, 1]) < r[i] - tol)
        )
        offset = xy[None, :, :] - a[:, None, :]
        projection = np.einsum("pni,pi->pn", offset, step)
        t = (projection / np.maximum(1e-20, np.sum(step**2, axis=1))[:, None]).clip(
            0, 1
        )
        miss = offset - step[:, None, :] * t[:, :, None]
        distance2 = np.einsum("pni,pni->pn", miss, miss)
        blocked = (
            (distance2 < np.maximum(0, r[i, None] + r - tol) ** 2)
            & (indices != i[:, None])
            & (indices != j[:, None])
        )
        out[ix] = blocked.sum(1) + outside
    return out


def canonical_rank(xy, kinds, width):
    """Choose one of the two reflected board orderings, even on a tie plateau."""

    def order(sign):
        return sorted(
            (int(k), round(y, 10), round(sign * (x - width / 2), 10), i)
            for i, ((x, y), k) in enumerate(zip(xy, kinds, strict=True))
        )

    a, b = order(1), order(-1)
    chosen = min((a, b), key=lambda seq: [q[:3] for q in seq])
    return {q[-1]: rank for rank, q in enumerate(chosen)}


def match(edges, weight, ranks, method):
    def key(e):
        i, j = sorted((ranks[e["i"]], ranks[e["j"]]))
        return -round(e[weight], 12), i, j

    sorted_edges = sorted(edges, key=key)
    if method == "exact":
        import networkx as nx

        graph = nx.Graph()
        for e in sorted_edges:
            graph.add_edge(e["i"], e["j"], weight=e[weight])
        selected = {tuple(sorted(q)) for q in nx.max_weight_matching(graph)}
        return [e for e in sorted_edges if (e["i"], e["j"]) in selected]
    taken = set()
    result = []
    for e in sorted_edges:
        if e["i"] not in taken and e["j"] not in taken:
            taken.update((e["i"], e["j"]))
            result.append(e)
    return result


def ladders(n, edges, kinds, visible, best, cfg):
    # Paths of equal length share the exponent. Maximize the unrooted product
    # first, then compare scores across lengths. Edges increase the stage.
    outgoing = [[] for _ in range(n)]
    for e in edges:
        i, j = e["i"], e["j"]
        if e["score"] >= cfg.ladder_min_edge:
            if kinds[i] > kinds[j]:
                i, j = j, i
            outgoing[i].append((j, e["score"]))
    winners = [(0.0, ()) for _ in range(n)]
    previous = [(1.0, (i,)) for i in range(n)]
    for length in range(1, cfg.ladder_max_edges + 1):
        current = []
        for i, successors in enumerate(outgoing):
            prod, path = max(
                (
                    (w * previous[j][0], (i,) + previous[j][1])
                    for j, w in successors
                    if previous[j][0]
                ),
                default=(0.0, ()),
            )
            current.append((prod, path))
            if length >= 2 and prod > 0:
                score = length / cfg.ladder_max_edges * prod ** (1 / length)
                if score > winners[i][0]:
                    winners[i] = (score, path)
        previous = current
    scores = np.array([x[0] for x in winners])
    active = max(
        (
            s
            for i, (s, _) in enumerate(winners)
            if (visible[i] or best[i] >= cfg.ladder_min_edge)
        ),
        default=0.0,
    )
    return scores, max(winners, default=(0.0, ()))[1], float(active)


def evaluate(obs: SpatialObservation, config: StrategyConfig = DEFAULT):
    start = perf_counter_ns()
    cfg = config
    objects = obs.objects
    n = len(objects)
    K = len(obs.radii)
    w, h = obs.width, obs.height
    xy = np.array(
        [(o.x - obs.board_left, o.y - obs.floor_y) for o in objects], float
    ).reshape(-1, 2)
    k = np.array([o.kind for o in objects], int)
    r = np.array([o.radius for o in objects], float)
    x, y = xy.T
    above = np.array([o.first_contact is not False for o in objects], bool)
    left, right, bottom = x - r, w - x - r, y - r
    wall = np.minimum(left, right)
    c_floor = np.exp(-bottom.clip(min=0) / (cfg.corner_floor_h * h))
    c_left = c_floor * np.exp(-left.clip(min=0) / (cfg.corner_side_w * w))
    c_right = c_floor * np.exp(-right.clip(min=0) / (cfg.corner_side_w * w))
    corners = np.maximum(c_left, c_right)
    large = np.flatnonzero(k >= K - 3)
    if len(large) > 2:
        # Include every boundary tie. The opponent metric still uses the two largest.
        large = large[r[large] >= np.partition(r[large], -2)[-2]]
    corner = (
        float(np.average(corners[large], weights=r[large] ** 2)) if len(large) else 0.0
    )
    largest = r[large].max(initial=0)
    opp = max(
        (
            c_left[i] * c_right[j]
            for i in large
            for j in large
            if i != j and max(r[i], r[j]) == largest
        ),
        default=0.0,
    )
    profiles, op = rays(obs, xy, r, cfg)
    depth, span, legal = (
        float(np.mean([q[a] for q in profiles]))
        for a in ("depth", "width", "legal_fraction")
    )
    i, j = np.where(np.triu(np.abs(k[:, None] - k) <= 1, 1))
    dist = np.linalg.norm(xy[i] - xy[j], axis=1)
    ok = dist > 1e-8
    i, j, dist = i[ok], j[ok], dist[ok]
    rad = r[i] + r[j]
    gap = np.maximum(0, dist - rad)
    fraction = gap / dist
    block = np.minimum(
        blockers(xy, r, i, j, fraction, obs, cfg.tolerance),
        blockers(xy, r, j, i, fraction, obs, cfg.tolerance),
    )
    denom = np.maximum(rad, 1e-8) * cfg.pair_radius_scale
    path = np.exp(-cfg.blocker_decay * block)
    score = np.exp(-gap / denom) * path * (0.5 + 0.5 * np.maximum(op[i], op[j]))
    alignment = np.exp(-np.abs(y[i] - y[j]) / denom)
    pair, ladder = [], []
    best = np.zeros(n)
    for a, b, d, num, p, v, align in zip(
        i, j, gap, block, path, score, alignment, strict=True
    ):
        edge = dict(
            i=int(a),
            j=int(b),
            gap=float(d),
            blockers=int(num),
            path=float(p),
            score=float(v),
        )
        if k[a] == k[b]:
            pair.append(edge | dict(alignment=float(align), row_score=float(v * align)))
            best[a] = max(best[a], v)
            best[b] = max(best[b], v)
        else:
            ladder.append(edge)
    ranks = canonical_rank(xy, k, w)
    matched = match(pair, "score", ranks, cfg.pair_matching)
    rows = match(pair, "row_score", ranks, cfg.pair_matching)
    for edge in matched:
        edge["matched"] = True
    for edge in rows:
        edge["row_matched"] = True
    pair_sum = sum(e["score"] for e in matched)
    P = 2 * pair_sum / max(n, 1)
    P_row = 2 * sum(e["row_score"] for e in rows) / max(1, n)
    visible = np.isin(
        k, [j for j in (obs.current_kind, obs.next_kind) if j is not None]
    ) & (op > 0)
    connectivity, path_ids, active = ladders(n, ladder, k, visible, best, cfg)
    small = k <= K - 4
    dx = x[None, :] - x[:, None]
    close = (
        (k >= k[:, None] + 2)
        & (np.abs(dx) <= r + 2 * r[:, None])
        & (np.abs(y - y[:, None]) <= r + r[:, None])
    )
    l, rgt = (close & (dx < 0)).any(1), (close & (dx > 0)).any(1)
    lateral = small & ((l & rgt) | (l & (right <= r)) | (rgt & (left <= r)))
    trapped = lateral * (1 - op) * (1 - best)
    trap = float(trapped[small].mean()) if small.any() else 0.0
    margin = float(1 - (y + r)[above].max(initial=0) / h)
    features = dict(
        zip(
            NAMES,
            map(
                float,
                (
                    opp if cfg.use_opposite_corner else corner,
                    P_row if cfg.use_row else P,
                    connectivity.max(initial=0),
                    (depth + span) / 2,
                    1 - trap,
                    np.clip(margin, 0, 1),
                ),
            ),
            strict=True,
        )
    )
    total = sum(
        weight * features[name] for name, weight in zip(NAMES, cfg.weights, strict=True)
    )
    data = np.column_stack(
        (
            left / w,
            right / w,
            bottom / h,
            (h - y - r) / h,
            corners,
            op,
            best,
            trapped,
            connectivity,
        )
    )
    per = tuple(
        dict(
            zip(FEATURES, map(float, a), strict=True),
            lateral_trap=bool(lateral[idx]),
            large=idx in large,
        )
        for idx, a in enumerate(data)
    )
    by_kind = {}
    for kind in np.unique(k):
        group = k == kind
        m = [edge for edge in matched if k[edge["i"]] == kind]
        by_kind[str(kind)] = dict(
            n=int(group.sum()),
            pairs=len(m),
            pair=float(2 * sum(e["score"] for e in m) / group.sum()),
            coverage=float(2 * len(m) / group.sum()),
            ladder_coverage=float((connectivity[group] > 0).mean()),
        )
    return StrategyResult(
        float(total),
        features,
        per,
        tuple(pair),
        tuple(path_ids),
        tuple(profiles),
        dict(
            corner=bool(len(large)),
            opposite=len(large) >= 2,
            pair=bool(pair),
            ladder=bool(path_ids),
            open=True,
            trap_avoid=bool(small.any()),
            safety=bool(above.any()),
        ),
        dict(
            estimated=obs.estimated,
            valid=obs.rejected == 0 and bool(ok.all()),
            rejected=obs.rejected,
            boundary_overlap=int(((wall < 0) | (bottom < 0)).sum()),
            coincident=int((~ok).sum()),
            unknown_contact=sum(o.first_contact is None for o in objects),
            preview_fraction=sum(
                v is not None for v in (obs.current_kind, obs.next_kind)
            )
            / 2,
        ),
        dict(ms=(perf_counter_ns() - start) / 1e6),
        dict(
            corner=corner,
            opposite=float(opp),
            pair=P,
            pair_row=P_row,
            pair_mean=pair_sum / max(1, len(matched)),
            matched=len(matched),
            by_kind=by_kind,
            large_count=int((k >= K - 3).sum()),
            max_kind=int(k.max(initial=-1)),
            ladder_mean=float(connectivity.mean()) if n else 0.0,
            ladder_active=active,
            ladder_length=max(0, len(path_ids) - 1),
            depth=depth,
            width=span,
            legal_fraction=legal,
            trap_ratio=trap,
            margin=margin,
            exceed=max(0.0, -margin),
            timer_fraction=obs.timer_fraction,
        ),
    )
