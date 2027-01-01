"""Paired comparisons of policies on actual saved states.

The primary evaluation still starts every game from an empty board. These
secondary estimates weight boards equally, hold future stream order fixed,
and resample training pairs and whole source games on separate axes.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import write_json

from .curves import read
from .policy_bank import (
    HORIZONS,
    METRICS,
    POLICIES,
    STREAMS,
    contract,
    label,
    result_path,
    verify,
)
from .protocol import read_protocol

PAIRS = (
    ("s0", "a3"),
    ("s0", "b3"),
    ("a3", "b3"),
    ("d3", "c3"),
    ("s0", "a4"),
    ("s0", "b4"),
    ("a4", "b4"),
    ("d4", "c4"),
    ("a3", "d4"),
    ("b3", "c4"),
    ("a3", "a4"),
    ("b3", "b4"),
    ("c3", "c4"),
    ("d3", "d4"),
)
ROOT = ("entropy", "probability", "edge", "left", "center")
LABELS = (*ROOT, *(f"{k}_{h}" for h in HORIZONS for k in METRICS))


def summaries(record):
    obs = record["samples"]
    columns = [record["root"][k] for k in ROOT]
    rows = np.asarray(
        [[[q[k] for k in METRICS] for q in r["outcomes"]] for r in obs], float
    )
    if rows.shape != (STREAMS, len(HORIZONS), len(METRICS)):
        raise ValueError("incomplete stream observations")
    return [*columns, *rows.mean(0).ravel()]


def bootstrap(groups, values, *, draws=10000, seed=715013):
    """Return nominal percentile intervals, preserving all related roots and streams."""
    x = np.asarray(values, dtype=float)
    if (
        x.ndim != 3
        or not np.isfinite(x).all()
        or x.shape[1] != len(groups)
        or not all(x.shape)
        or draws <= 0
    ):
        raise ValueError("expected seed pairs by boards by statistics")
    k, n, m = x.shape
    game, col = np.unique(groups, return_inverse=True)
    counts = np.bincount(col)
    y = np.zeros((len(game), k, m))
    np.add.at(y, col, x.transpose(1, 0, 2))
    rng = np.random.default_rng(seed)
    sampled = np.empty((draws, m))
    for offset in range(0, draws, 128):
        batch = min(draws - offset, 128)
        seeds = rng.integers(k, size=(batch, k))
        row = rng.integers(len(game), size=(batch, len(game)))
        multiplicity = np.zeros((batch, len(game)), dtype=float)
        np.add.at(multiplicity, (np.arange(batch)[:, None], row), 1)
        weights = multiplicity / (multiplicity @ counts)[:, None]
        blocks = (weights @ y.reshape(len(game), k * m)).reshape(batch, k, m)
        sampled[offset : offset + batch] = blocks[
            np.arange(batch)[:, None], seeds
        ].mean(1)
    limits = np.quantile(sampled, [0.025, 0.975], axis=0)
    return dict(
        roots=n,
        games=len(game),
        replicates=k,
        draws=draws,
        per_seed=x.mean(1),
        mean=x.mean((0, 1)),
        ci=limits.T if len(game) > 1 else None,
    )


def contrast(roots, measure_a, measure_b, actions_a, actions_b, *, draws=10000):
    values = measure_b - measure_a
    if (
        measure_a.shape != measure_b.shape
        or values.shape[-1] != len(LABELS)
        or (actions_a.shape != actions_b.shape or actions_a.shape != values.shape[:2])
    ):
        raise ValueError("unpaired records")
    distances = np.abs(actions_a - actions_b)
    features = (*LABELS, "agreement", "distance_bins")
    joined = np.concatenate(
        [values, (distances == 0)[..., None], distances[..., None]], 2
    )
    summary = bootstrap([b["episode_seed"] for b in roots], joined, draws=draws)
    effects = {}
    for i, metric in enumerate(features):
        effects[metric] = dict(
            mean=float(summary["mean"][i]),
            per_seed=summary["per_seed"][:, i].tolist(),
            ci=summary["ci"][i].tolist() if summary["ci"] is not None else None,
        )
    q = values[:, :, LABELS.index("score_20")].mean(0)
    examples = [
        dict(
            index=roots[i]["index"],
            phase=roots[i]["phase"],
            delta=float(q[i]),
            reference=actions_a[:, i].tolist(),
            comparison=actions_b[:, i].tolist(),
        )
        for i in (q.argmin(), q.argmax())
    ]
    strata = {}
    for phase in sorted({b["phase"] for b in roots}):
        mask = np.asarray([b["phase"] == phase for b in roots])
        z = values[:, mask]
        strata[phase] = dict(
            n=int(mask.sum()),
            agreement=float((distances[:, mask] == 0).mean()),
            **{
                key: float(z[:, :, LABELS.index(key)].mean())
                for key in (
                    "score_5",
                    "score_20",
                    "score_50",
                    "survived_20",
                    "survived_50",
                )
            },
        )
    return dict(effects=effects, by_phase=strata, examples=examples)


def load_data(folder, signature, roots, arms, seeds):
    if (
        not roots
        or len({b["index"] for b in roots}) != len(roots)
        or len(set(arms)) != len(arms)
        or len(set(seeds)) != len(seeds)
        or not seeds
        or not arms
    ):
        raise ValueError("duplicated or empty cohort")
    values = {arm: np.empty((len(seeds), len(roots), len(LABELS))) for arm in arms}
    actions = {arm: np.empty((len(seeds), len(roots)), int) for arm in arms}
    specs = {}
    for a in arms:
        for seed in seeds:
            name = label(a, seed)
            info = read(folder / "policy-bank" / name / "manifest.json")
            spec = info["policy"]
            if info["signature"] != signature:
                raise ValueError("mismatched observation contract")
            specs[name] = spec
    files = []
    for i, r in enumerate(roots):
        checks = []
        for j, s in enumerate(seeds):
            for a in arms:
                name = label(a, s)
                path = result_path(folder, name, r["index"])
                row = read(path)
                provenance = digest_obj(
                    [signature, name, specs[name], r["state_hash"], r["index"]]
                )
                sha = row.pop("sha")
                if row["signature"] != provenance or digest_obj(row) != sha:
                    raise ValueError("mismatched result")
                files.append(sha)
                checks.append(row)
                actions[a][j, i] = row["root"]["action"]
                values[a][j, i] = summaries(row)
        verify(r, checks)
    return specs, digest_obj(files), values, actions


def analyze(folder, arms, seeds, count):
    bank, sig = contract(folder)
    if not 1 <= count <= len(bank):
        raise ValueError("missing sample")
    roots = [q for q in bank[:count] if q["split"] != "test"]
    models, receipts, values, actions = load_data(folder, sig, roots, arms, seeds)
    return summarize(roots, sig, arms, seeds, models, receipts, values, actions)


def summarize(roots, sig, arms, seeds, models, receipts, values, actions):
    means = {}
    for name in arms:
        bins = np.bincount(actions[name].ravel(), minlength=512)
        means[name] = dict(
            values=dict(zip(LABELS, values[name].mean((0, 1)).tolist(), strict=True)),
            actions=bins.tolist(),
            per_seed=values[name].mean(1).tolist(),
        )
    paired = {}
    for a, b in PAIRS:
        if a in arms and b in arms:
            paired[b + "-" + a] = contrast(
                roots, values[a], values[b], actions[a], actions[b]
            )
    if not paired:
        raise ValueError("no matched comparison")
    return dict(
        roots=len(roots),
        games=len({q["episode_seed"] for q in roots}),
        streams=STREAMS,
        seeds=list(seeds),
        inputs=models,
        fields=LABELS,
        sha256=receipts,
        contract=sig,
        split=dict(Counter(q["split"] for q in roots)),
        draws=10000,
        means=means,
        paired=paired,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", choices=POLICIES)
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument(
        "--train",
        nargs="+",
        type=int,
        default=list(map(int, read_protocol()["parent_by_train_seed"])),
    )
    args = ap.parse_args()
    result = analyze(args.folder, args.arms, args.train, args.count)
    tag = (
        "-".join(args.arms)
        + "-"
        + str(args.count)
        + "-"
        + "-".join(map(str, args.train))
    )
    write_json(args.folder / f"policies-{tag}.json", result)
    print(tag, result["games"], result["roots"])
    for key, stats in result["paired"].items():
        eff = stats["effects"]
        print(
            key,
            "agreement",
            eff["agreement"]["mean"],
            "score_20",
            eff["score_20"],
            "score_50",
            eff["score_50"],
        )


if __name__ == "__main__":
    main()
