"""Auditable snapshot metrics and overlay geometry independent of the live policy."""

import json
from functools import lru_cache

import numpy as np

from experiment_runtime.studies import CLASSIC

from .config import FEATURES, NAMES, StrategyConfig
from .evaluator import evaluate
from .observation import SpatialObject, SpatialObservation


@lru_cache(maxsize=1)
def geometry():
    p = json.loads(CLASSIC.read_bytes())
    return dict(
        board_left=0.0,
        floor_y=0.0,
        board_right=p["board_width"],
        danger_y=p["danger_line"],
        spawn_y=p["drop_height"],
        radii=tuple(t["radius"] for t in p["tokens"]),
        capacity=p["max_observed_objects"],
    )


def from_rows(objects, *, current=None, upcoming=None, tick=0, **kwargs):
    board = geometry()
    rows = tuple(SpatialObject(i, k, x, y, board["radii"][k]) for i, k, x, y in objects)
    return SpatialObservation(
        rows, **board, current_kind=current, next_kind=upcoming, tick=tick, **kwargs
    )


def from_snapshot(row):
    return from_rows(
        row["objects"], current=row["current"], upcoming=row["next"], tick=row["tick"]
    )


def occupancy(obs, columns=96, rows=128):
    """Union of disks clipped to the playfield below the danger line. Cell centers."""
    x = obs.board_left + (np.arange(columns) + 0.5) * (obs.width / columns)
    y = obs.floor_y + (np.arange(rows) + 0.5) * (obs.height / rows)
    occupied = np.zeros((rows, columns), bool)
    for o in obs.objects:
        ix = slice(*np.searchsorted(x, [o.x - o.radius, o.x + o.radius]))
        iy = slice(*np.searchsorted(y, [o.y - o.radius, o.y + o.radius]))
        occupied[iy, ix] |= (x[ix] - o.x) ** 2 + (y[iy, None] - o.y) ** 2 <= o.radius**2
    return float(occupied.mean())


def residual(obs, result=None):
    r = result or evaluate(obs)
    return dict(
        occupancy=occupancy(obs),
        height=max((o.y + o.radius - obs.floor_y for o in obs.objects), default=0.0),
        open_width=r.diagnostics["width"],
        trap_ratio=r.diagnostics["trap_ratio"],
        margin=r.diagnostics["margin"],
        safety=r.features["safety"],
    )


def overlay(obs, result=None):
    result = result or evaluate(obs)
    return dict(
        width=obs.width,
        height=obs.height,
        tick=obs.tick,
        current=obs.current_kind,
        upcoming=obs.next_kind,
        estimated=obs.estimated,
        validity=result.validity,
        total=result.total,
        metrics=result.features,
        diagnostic={
            k: result.diagnostics[k]
            for k in ("margin", "width", "trap_ratio", "pair_row", "opposite")
        },
        objects=[
            dict(
                id=o.object_id,
                kind=o.kind,
                x=o.x - obs.board_left,
                y=o.y - obs.floor_y,
                r=o.radius,
                confidence=o.confidence,
                **q,
            )
            for o, q in zip(obs.objects, result.per_object, strict=True)
        ],
        ladder=result.ladder_path,
        pairs=[e for e in result.pair_edges if e.get("matched")],
        rays=[
            dict(radius=q["radius"], height=q["height"], x=q["x"])
            for q in result.ray_profile
        ],
    )


def snapshot_metrics(row):
    obs = from_snapshot(row)
    v = evaluate(obs)
    exact = evaluate(obs, StrategyConfig(pair_matching="exact"))
    metrics = dict(
        index=row["index"],
        episode_seed=row["episode_seed"],
        phase=row["phase"],
        split=row["split"],
        source=row["source"],
        state=row["state_hash"],
        n=len(obs.objects),
        max_kind=row["max_kind"],
        current_score=row["score"],
        clearance=row["clearance"],
        occupancy=occupancy(obs),
        turn=row["turn"],
        e=v.total,
        **v.features,
        pair_exact=exact.features["pair"],
        e_exact=exact.total,
        row=v.diagnostics["pair_row"],
        opp=v.diagnostics["opposite"],
        active=v.diagnostics["ladder_active"],
        width=v.diagnostics["width"],
        mean_pair=v.diagnostics["pair_mean"],
        large=v.diagnostics["large_count"],
        applicable=v.applicability["corner"],
        timing_ms=v.timing["ms"],
        exact_ms=exact.timing["ms"],
    )
    if not v.validity["valid"] or exact.total + 1e-8 < v.total:
        raise ValueError("invalid recovered snapshot or matching")
    return metrics


def as_public(obs, p):
    x = np.zeros((p.cap, 4 + p.K), np.float32)
    m = np.zeros(p.cap, bool)
    g = np.zeros(2 * p.S + 3, np.float32)
    for i, o in enumerate(obs.objects):
        x[i, :2] = ((o.x - obs.board_left) / p.width, (o.y - obs.floor_y) / p.height)
        x[i, 4 + o.kind] = 1
        m[i] = True
    if obs.current_kind is not None:
        g[obs.current_kind] = 1
    if obs.next_kind is not None:
        g[p.S + obs.next_kind] = 1
    return {"objects": x, "object_mask": m, "global": g}


def parity(folder, rows):
    from time import perf_counter

    from scipy.stats import spearmanr

    from perception.data.schemas import write_json

    from .batch import extract
    from .futures import new_world

    _, p = new_world()
    stats = [snapshot_metrics(row) for row in rows]
    data = [as_public(from_snapshot(r), p) for r in rows]
    b = {k: np.stack([q[k] for q in data]) for k in data[0]}
    danger = geometry()["danger_y"]
    t = perf_counter()
    native, objects = extract(b, p, danger, details=True, native=True)
    ms = (perf_counter() - t) * 1000 / len(rows)
    ref, tokens = extract(b, p, danger, details=True, native=False)
    error = np.abs(ref - native)

    def pct(a):
        return dict(
            zip(
                ("p50", "p95", "p99"),
                map(float, np.percentile(a, [50, 95, 99])),
                strict=True,
            )
        )

    timing = []
    for i in range(len(rows)):
        view = {k: a[i] for k, a in b.items()}
        t = perf_counter()
        extract(view, p, danger, details=True, native=True)
        timing.append((perf_counter() - t) * 1000)
    report = dict(
        n=len(rows),
        native_ms=pct(timing),
        native_batch_ms=ms,
        python_ms=pct([q["timing_ms"] for q in stats]),
        exact_ms=pct([q["exact_ms"] for q in stats]),
        max_global_error=float(error.max()),
        max_object_error=float(np.max(np.abs(tokens - objects))),
        mae_by_global=dict(zip(NAMES, map(float, error.mean(0)), strict=True)),
        mae_by_object=dict(
            zip(
                FEATURES, map(float, np.abs(tokens - objects).mean((0, 1))), strict=True
            )
        ),
    )
    for key in ("e", "pair"):
        a = np.asarray([q[key] for q in stats])
        z = np.asarray([q[key + "_exact"] for q in stats])
        report[key] = dict(
            mae=float(np.abs(a - z).mean()),
            max=float(np.abs(a - z).max()),
            lower_fraction=float((z > a + 1e-9).mean()),
            spearman=float(spearmanr(a, z).statistic),
        )
    write_json(folder / "static.json", stats)
    write_json(folder / "parity.json", report)
    return report
