"""Crossed, matched analysis of frozen deterministic policies on common seeds."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import write_json
from planning.spatial.config import NAMES
from planning.spatial.stages import summarize

from .evidence import JOB, NAME
from .freeze import ANALYSIS, PROTOCOL
from .panel_data import read_panel
from .statistics import (
    adoption,
    describe,
    interval,
    paired_games,
    seed_matrix,
    survival,
)

SPATIAL = ("b1", "b4", "b6", "b7")
METRICS = (
    "score",
    "drops",
    "ticks",
    "watermelon",
    "number_removed",
    "same_drop_extensions",
    "cross_drop_extensions",
    "min_margin",
)
EXTRA = (
    "merges",
    "longest_chain",
    "same_drop_extensions",
    "cross_drop_extensions",
    "min_margin",
    "action_mean",
    "action_edge",
    "action_middle",
    "max_tier",
    "first_high_stage_drop",
    "first_corner_drop",
    "post_top_drops",
    "shaping_sum",
    "base_reward",
)


def spread(vals):
    xs = np.asarray([v for v in vals if v is not None], dtype=float)
    if not len(xs):
        return dict(n=0)
    return dict(
        n=len(xs),
        mean=float(xs.mean()),
        sd=float(xs.std(ddof=1)) if len(xs) > 1 else None,
        **{
            k: float(v)
            for k, v in zip(
                ("p10", "median", "p90"), np.quantile(xs, [0.1, 0.5, 0.9]), strict=True
            )
        },
    )


def pooled(group):
    return [q for seed in sorted(group) for q in group[seed]]


def arm(group):
    games = pooled(group)
    per_seed = {str(s): describe(rows) for s, rows in group.items()}
    mean_by_seed = [v["mean"] for v in per_seed.values()]
    geometry = {key: spread(q[key] for q in games) for key in EXTRA}
    for key in NAMES:
        for prefix in ("drop_mean_", "time_mean_"):
            geometry[prefix + key] = spread(r[prefix + key] for r in games)
    for field in ("first_large_position", "first_corner_position"):
        for i, coord in enumerate(("x", "y")):
            geometry[field + "_" + coord] = spread(
                q[field][i] for q in games if q[field] is not None
            )
    score = {}
    for key in ("raw_at", "fixed_ticks"):
        score[key] = {
            str(h): spread(q[key].get(str(h)) for q in games)
            for h in (
                PROTOCOL["fixed_drop_horizons"]
                if key == "raw_at"
                else (5000, 10000, 25000)
            )
        }
    return dict(
        training=per_seed,
        seed_summary=spread(mean_by_seed),
        overall=describe(games),
        survival=survival(games),
        survival_ticks=survival(games, "ticks"),
        completion=dict(Counter(q["termination_reason"] for q in games)),
        stages=summarize([r["stage"] for r in games]),
        features=geometry,
        fixed=score,
        completed_cycles={
            unit: spread(v for q in games for v in q[unit])
            for unit in ("removal_drops", "removal_ticks")
        },
        first_clear_delays={
            unit: spread(q[unit] for q in games)
            for unit in ("first_clear_tick", "first_clear_drop")
        },
        maximum=max(q["score"] for q in games),
        per_game_ms=spread(q["runtime_s"] * 1000 for q in games),
    )


def quantile_differences(a, b, draws=10000, seed=71431):
    """Difference of P10s and medians, with the same training/game resample in both arms."""
    first, second = [seed_matrix(v, "score") for v in (a, b)]
    if first[:2] != second[:2]:
        raise ValueError("unmatched quantile groups")
    m = np.stack([first[2], second[2]])
    _, n, k = m.shape
    rng = np.random.default_rng(seed)
    p = [0.1, 0.5, 0.9]
    delta = np.diff(np.quantile(m, p, axis=(1, 2)), axis=1).ravel()
    out = []
    for j in range(0, draws, 128):
        batch = min(128, draws - j)
        train = rng.integers(n, size=(batch, n, 1))
        games = rng.integers(k, size=(batch, 1, k))
        quantiles = np.quantile(m[:, train, games], p, axis=(2, 3))
        out.append(quantiles[:, 1] - quantiles[:, 0])
    estimates = np.concatenate(out, axis=1)
    return {
        key: dict(delta=float(delta[i]), ci=interval(estimates[i]))
        for i, key in enumerate(("p10", "median", "p90"))
    }


def common_last(a, b):
    """Subtract scores at the last jointly survived drop. No causal decomposition."""
    left, right = {}, {}
    if any(not q["terminal"] for q in pooled(a) + pooled(b)):
        return None
    if set(a) != set(b):
        raise ValueError("mismatched seeds")
    for s in a:
        left[s], right[s] = [], []
        for x, z in zip(a[s], b[s], strict=True):
            if x["seed"] != z["seed"]:
                raise ValueError("unmatched environment")
            stop = min(x["drops"], z["drops"]) - 1
            for r, dest in [(x, left[s]), (z, right[s])]:
                prior = r["scores"][stop - 1] if stop > 0 else 0
                dest.append(dict(seed=r["seed"], common=prior, tail=r["score"] - prior))
    return {m: paired_games(left, right, m) for m in ("common", "tail")}


def cycle_support(a, b, *, draws=10000):
    """Unconditional probabilities keep every start even when neither arm clears."""

    def hit(group, count):
        return {
            s: [
                dict(seed=q["seed"], value=int(q["number_removed"] >= count))
                for q in rows
            ]
            for s, rows in group.items()
        }

    first, repeated = [
        paired_games(hit(a, i), hit(b, i), "value", draws=draws) for i in (1, 2)
    ]
    wins = sum(q > 0 for q in repeated["per_train_seed"])
    return dict(
        first=first,
        repeated=repeated,
        positive_repeat_seeds=wins,
        supported=bool(
            first["delta"] >= 0
            and repeated["delta"] > 0
            and wins >= PROTOCOL["primary"]["minimum_repeat_train_seeds"]
        ),
    )


def contrast(a, b, *, draws=None):
    d = PROTOCOL["adoption"]
    n = draws or d["bootstrap"]
    effects = {k: paired_games(a, b, k, draws=n) for k in METRICS}
    score = effects["score"]
    criteria = adoption(
        describe(pooled(a)),
        describe(pooled(b)),
        score,
        latency=d["latency_ms"],
        relative=d["relative_score"],
        tolerance=d["maximum_regression"],
    )
    positive = sum(delta > 0 for delta in score["per_train_seed"])
    repeated = positive >= PROTOCOL["primary"]["minimum_repeat_train_seeds"]
    cycles = cycle_support(a, b, draws=n)
    criteria.update(
        positive_training_seeds=positive,
        repeated=repeated,
        meets_score_and_repeat_rule=criteria["eligible"] and repeated,
        long_horizon_supported=criteria["eligible"]
        and repeated
        and (
            cycles["supported"]
            or not PROTOCOL["primary"]["repeat_gain_required_for_deployment"]
        ),
    )
    horizons = {}
    for key in ("raw_at", "fixed_ticks"):

        def expand(arm, h):
            return {
                s: [dict(seed=q["seed"], value=q[key][h]) for q in rows]
                for s, rows in arm.items()
            }

        values = sorted({h for g in pooled(a) + pooled(b) for h in g[key]}, key=int)
        horizons[key] = {
            h: paired_games(expand(a, h), expand(b, h), "value", draws=n)
            if all(q[key].get(h) is not None for q in pooled(a) + pooled(b))
            else None
            for h in values
        }
    return dict(
        train_seeds=sorted(a),
        effects=effects,
        cycles=cycles,
        quantiles=quantile_differences(a, b, n),
        criteria=criteria,
        common=common_last(a, b),
        fixed=horizons,
    )


def prepare(panels):
    """Check the same underlying environment for each initial seed across all models."""
    if not panels:
        raise ValueError("empty comparison")
    p = panels[0]["meta"]
    common = ("env", "seeds", "panel", "replicate", "profile")
    initial = {}
    groups = defaultdict(dict)
    models = []
    for run in panels:
        m = run["meta"]
        if any(m[k] != p[k] for k in common):
            raise ValueError("cannot pool changed profiles or distinct panels")
        seed = m["train_seed"]
        for mode, data in run["data"].items():
            tag = run["tag"] if mode == "clean" else run["tag"] + "/" + mode
            if seed in groups[tag]:
                raise ValueError("duplicate policy evaluation")
            groups[tag][seed] = data
            if [q["seed"] for q in data] != m["seeds"]:
                raise ValueError("paired seeds changed")
            for g in data:
                root, other = initial.get(g["seed"], (g["initial_hash"], []))
                tokens = g["tokens"]
                if (
                    root != g["initial_hash"]
                    or other[: len(tokens)] != tokens[: len(other)]
                ):
                    raise ValueError("initial state or public stream changed")
                if len(tokens) >= len(other):
                    initial[g["seed"]] = (root, tokens)
        models.append(
            dict(
                tag=run["tag"],
                actor=m["actor_sha256"],
                train_seed=seed,
                job=m["job"],
                git=m["git_commit"],
                parent=m["training_job"],
                cost=run["cost"],
                identity=m["identity"],
                freeze=m["freeze"],
                checkpoint=run["receipt"]["artifacts"]["run-manifest"]["sha256"],
            )
        )
    return dict(groups), models


def restrict(group, seeds):
    return {s: group[s] for s in seeds}


def comparisons(groups):
    """No model choice depends on a test score. Preserve small and expanded spatial pairs."""
    order = ANALYSIS["spatial"]["seed_order"]
    targets = ANALYSIS["long"]["train_seeds"]
    for phase in (3, 4):
        for l, r in ANALYSIS["long"]["score_comparisons"]:
            a = l if l == "s0" else l + str(phase)
            b = r + str(phase)
            if a in groups and b in groups:
                if set(groups[a]) != set(targets) or set(groups[b]) != set(targets):
                    raise ValueError("missing primary training seeds")
                yield b + "-" + a, groups[a], groups[b]
    for a, b in ANALYSIS["long"]["equal_total"] + ANALYSIS["long"]["additional"]:
        if a in groups and b in groups:
            yield b + "-" + a, groups[a], groups[b]
    if not {"d3", "c3"} <= set(groups):
        return
    spatial = {k: groups.get("sp-" + k, {}).copy() for k in SPATIAL}
    for target, other in (("b1", "d3"), ("b7", "c3")):
        if set(spatial[target]) & set(groups[other]):
            raise ValueError("duplicate reusable training arm")
        spatial[target].update(groups[other])
    for b in ANALYSIS["spatial"]["candidates"]:
        for count in (3, 5):
            ids = order[:count]
            if set(ids) <= set(spatial[b]) and set(ids) <= set(spatial["b1"]):
                a1, b1 = restrict(spatial["b1"], ids), restrict(spatial[b], ids)
                groups["b1-" + str(count)] = a1
                groups[b + "-" + str(count)] = b1
                yield f"{b}-b1-{count}", a1, b1


def analyze(panels):
    groups, models = prepare(panels)
    m = panels[0]["meta"]
    name = m["panel"]
    if name in ("stage", "test"):
        pairs = {tag: contrast(a, b) for tag, a, b in comparisons(groups)}
    elif name == "sensor":
        pairs = {
            tag: contrast(groups[tag.split("/")[0]], data)
            for tag, data in groups.items()
            if "/" in tag
        }
        baseline = "d3"
        if baseline in groups:
            for tag, records in groups.items():
                if not tag.startswith(baseline):
                    mode = tag[tag.index("/") :] if "/" in tag else ""
                    pairs[tag + "-" + baseline + mode] = contrast(
                        groups[baseline + mode], records
                    )
    else:
        pairs = {}
    return dict(
        panel=name,
        replicate=m["replicate"],
        profile=m["profile"],
        protocol=digest_obj(PROTOCOL),
        analysis=digest_obj(ANALYSIS),
        environment=digest_obj(m["seeds"]),
        models=models,
        arms={k: arm(rows) for k, rows in groups.items()},
        pairs=pairs,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial/campaign"))
    args = ap.parse_args()
    if not NAME.fullmatch(args.name) or any(not JOB.fullmatch(j) for j in args.jobs):
        raise ValueError("invalid panel group")
    panels = [read_panel(args.folder / j) for j in args.jobs]
    out = analyze(panels)
    write_json(args.folder.parent / f"panels-{args.name}.json", out)
    for tag, v in out["pairs"].items():
        q = v["effects"]["score"]
        print(
            tag,
            round(q["delta"], 2),
            np.round(q["ci"], 2).tolist(),
            np.round(q["per_train_seed"], 2).tolist(),
        )


if __name__ == "__main__":
    main()
