"""Snapshot diagnostics. Separation by original game precedes any model fitting."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import digest, write_json
from planning.long_horizon.statistics import cluster_mean, clustered_spearman

from .config import NAMES
from .diagnostics import from_snapshot, parity, snapshot_metrics
from .evaluator import evaluate
from .futures import HORIZONS, STREAMS

PREDICTORS = ("e", *NAMES, "row", "opp", "active", "width", "mean_pair", "pair_exact")
MEASURES = ("score", "survived", "high_gain", "clears", "longest_chain")


def read(path):
    return json.loads(path.read_bytes())


def validate(group, root):
    if group.get("snapshot", group.get("root")) != root["state_hash"]:
        raise ValueError("root mismatch")
    samples = group["samples"]
    if [q["stream"] for q in samples] != list(range(STREAMS)):
        raise ValueError("incomplete future streams")
    for q in samples:
        if [q["horizon"] for q in q["outcomes"]] != list(HORIZONS):
            raise ValueError("missing horizon")
    return samples


def summarize_streams(samples):
    return {
        f"{metric}_{h}": float(np.mean([q["outcomes"][i][metric] for q in samples]))
        for i, h in enumerate(HORIZONS)
        for metric in MEASURES
    }


def point_rho(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def stratified(rows, y):
    summary = {}
    for name in (
        "phase",
        "source",
        "n",
        "max_kind",
        "current_score",
        "clearance",
        "occupancy",
    ):
        v = np.array([r[name] for r in rows])
        labels = (
            v
            if v.dtype.kind in "US"
            else np.searchsorted(np.percentile(v, [33, 67]), v)
        )
        groups = []
        for label in np.unique(labels):
            mask = labels == label
            groups.append(
                dict(
                    group=str(label),
                    n=int(mask.sum()),
                    value_min=None if v.dtype.kind in "US" else float(min(v[mask])),
                    value_max=None if v.dtype.kind in "US" else float(max(v[mask])),
                    score_20=float(y[mask].mean()),
                    rho={
                        k: point_rho(np.array([r[k] for r in rows])[mask], y[mask])
                        for k in ("e", *NAMES)
                    },
                )
            )
        summary[name] = groups
    return summary


def prediction(rows, targets, panel):
    # OLS nuisance terms are fit only on the training games. No fitted weights reach PPO.
    train = np.asarray([r["split"] == "train" for r in rows])
    test = np.asarray([r["split"] == panel for r in rows])
    if train.sum() < 20 or test.sum() < 3:
        return None
    base = np.array(
        [
            [
                1,
                r["max_kind"],
                r["current_score"],
                r["n"],
                r["clearance"],
                r["occupancy"],
                *(
                    r["phase"] == k
                    for k in ("early", "late", "danger", "top", "after_top")
                ),
                *(
                    r["source"] == k
                    for k in ("random", "heuristic", "history", "score-greedy")
                ),
            ]
            for r in rows
        ],
        float,
    )

    def errors(cols):
        x = np.column_stack([base, *[np.asarray([r[k] for r in rows]) for k in cols]])
        beta = np.linalg.lstsq(x[train], response[train], rcond=1e-8)[0]
        return float(np.mean((response[test] - x[test] @ beta) ** 2))

    data = {}
    for key, response in targets.items():
        mse = errors(())
        if mse < 1e-10:
            data[key] = None
            continue
        data[key] = dict(
            mse=mse,
            relative_reduction={
                name: 1.0 - errors(columns) / mse
                for name, columns in [
                    ("all", NAMES),
                    *((k, [k]) for k in ("e", *NAMES)),
                ]
            },
        )
    return dict(
        train_n=int(train.sum()), holdout_n=int(test.sum()), panel=panel, targets=data
    )


def classify(labels, actual):
    yes = np.asarray(labels, dtype=bool)
    real = np.asarray(actual, dtype=bool)
    tp = int((yes & real).sum())
    return dict(
        n=int(real.size),
        predicted=int(yes.sum()),
        actual=int(real.sum()),
        tp=tp,
        precision=tp / int(yes.sum()) if yes.any() else None,
        recall=tp / int(real.sum()) if real.any() else None,
        prevalence=float(real.mean()) if real.size else None,
    )


def physical_proxies(roots, futures):
    """Observed direct initial-ID merges and one-initial-radius displacement by drop five."""
    predictions = defaultdict(list)
    actual = []
    traps = []
    immobile = []
    ladder = []
    chains = []
    for row, samples in zip(roots, futures, strict=True):
        obs = from_snapshot(row)
        v = evaluate(obs)
        for s in samples:
            q = s["outcomes"][0]
            pairs = {tuple(p) for p in q["pairs"]}
            resolved = set(q["moved"]) | set(q["merged"])
            for edge in v.pair_edges:
                a, b = (obs.objects[edge[t]] for t in ("i", "j"))
                actual.append(tuple(sorted((a.object_id, b.object_id))) in pairs)
                near = edge["gap"] <= (a.radius + b.radius) * 0.75
                predictions["near"].append(near)
                predictions["blocked"].append(bool(edge["blockers"]))
                predictions["unblocked_near"].append(near and not edge["blockers"])
                predictions["row"].append(edge["row_score"] >= 0.25)
                predictions["accessible"].append(edge["score"] >= 0.25)
                predictions["matched"].append(edge.get("matched", False))
            if q["drops"] == 5:
                for i, o in enumerate(obs.objects):
                    if o.kind <= len(obs.radii) - 4:
                        traps.append(v.per_object[i]["trapped"] >= 0.5)
                        immobile.append(o.object_id not in resolved)
            ladder.append(v.features["ladder"] > 0)
            chains.append(q["longest_chain"] >= 2)
    return dict(
        pair={k: classify(v, actual) for k, v in predictions.items()},
        trap=classify(traps, immobile),
        ladder=classify(ladder, chains),
    )


def analyze(rows, metrics, groups, *, draws, panel):
    samples = [validate(g, r) for g, r in zip(groups, rows, strict=True)]
    outcomes = [summarize_streams(q) for q in samples]
    y = {k: np.asarray([q[k] for q in outcomes]) for k in outcomes[0]}
    x = {k: np.asarray([q[k] for q in metrics]) for k in PREDICTORS}
    games = [r["episode_seed"] for r in rows]
    return dict(
        n=len(samples),
        games=len(set(games)),
        streams=STREAMS,
        draws=draws,
        phases=dict(Counter(r["phase"] for r in rows)),
        splits=dict(Counter(r["split"] for r in rows)),
        censored_rollouts=sum(
            s["outcomes"][-1]["censored"] for q in samples for s in q
        ),
        simulated_drops=sum(len(s["actions"]) for q in samples for s in q),
        means={key: float(a.mean()) for key, a in y.items()},
        spearman=clustered_spearman(games, x, y, draws=draws),
        physical=physical_proxies(rows, samples),
        strata=stratified(metrics, y["score_20"]),
        prediction=prediction(metrics, y, panel),
        n_bias={k: point_rho([s["n"] for s in metrics], x[k]) for k in ("pair", "e")},
    )


def matched(folder, roots, metrics, draws):
    signature = read(folder / "branches/manifest.json")["signature"]
    rows = []
    geometry = []
    for root, m in zip(roots, metrics, strict=True):
        data = read(folder / "branches" / f"{root['index']:04}.json")
        trial = data["trial"]
        if (
            data["contract"] != signature
            or data["snapshot"] != root["state_hash"]
            or len(set(trial["options"])) != 64
            or trial["calls"] != 64
        ):
            raise ValueError("branch contract")
        geometry.append((m["width"], trial["viable"]))
        if trial["g0"] == trial["g1"]:
            continue
        a, b = (data["outcomes"][k] for k in ("g0", "g1"))
        if len(a) != STREAMS or len(b) != STREAMS:
            raise ValueError("missing branch")
        for left, right in zip(a, b, strict=True):
            u, v = left["tokens"], right["tokens"]
            if u[: len(v)] != v[: len(u)] or left["stream"] != right["stream"]:
                raise ValueError("unpaired branch")
        diff = {
            f"{metric}_{h}": float(
                np.mean([s["outcomes"][i][metric] for s in b])
                - np.mean([s["outcomes"][i][metric] for s in a])
            )
            for i, h in enumerate((1, 5, 20))
            for metric in MEASURES
        }
        rows.append(
            dict(
                index=root["index"],
                episode=root["episode_seed"],
                phase=root["phase"],
                g0=trial["g0"],
                g1=trial["g1"],
                corner=m["corner"],
                **diff,
            )
        )
    effects = {
        k: cluster_mean([r["episode"] for r in rows], [r[k] for r in rows], draws=draws)
        for k in (f"{metric}_{h}" for metric in MEASURES for h in (1, 5, 20))
    }
    rows.sort(key=lambda r: r["score_20"])
    return dict(
        roots=len(roots),
        disagree=len(rows),
        candidates=64,
        streams=STREAMS,
        draws=draws,
        effects=effects,
        viable_mean=float(np.mean(geometry, axis=0)[1]),
        width_rho=point_rho(*zip(*geometry, strict=True)),
        examples=dict(worst=rows[:3], best=rows[-3:]),
    )


def run(folder, which, count, draws, test=False):
    high = which.startswith("high-")
    panel = "test" if test else "val"
    if high:
        rows = read(folder / "baseline/high-stage.json")
        data = read(folder / f"baseline/{which}.json")
        if len(rows) != len(data):
            raise ValueError("high panel incomplete")
        stats = [snapshot_metrics(r) for r in rows]
    else:
        manifest = read(folder / "source-manifest.json")
        if digest(folder / "snapshots.json") != manifest["snapshots"]:
            raise ValueError("changed sample bank")
        roots = read(folder / "snapshots.json")
        if not (folder / "static.json").exists():
            parity(folder, roots)
        indices = [
            i for i, r in enumerate(roots[:count]) if test or r["split"] != "test"
        ]
        if len(roots) < count:
            raise ValueError("short bank")
        rows = [roots[i] for i in indices]
        stats = read(folder / "static.json")
        stats = [stats[i] for i in indices]
        if any(
            a["state_hash"] != b["state"] or a["episode_seed"] != b["episode_seed"]
            for a, b in zip(rows, stats, strict=True)
        ):
            raise ValueError("static feature mismatch")
        if which != "branches":
            data = [read(folder / which / f"{i:04}.json") for i in indices]
            signature = digest_obj(
                {
                    key: manifest[key]
                    for key in (
                        "version",
                        "native",
                        "source_code",
                        "profile",
                        "actor",
                        "streams",
                        "hold_ticks",
                        "horizons",
                        "histories",
                    )
                }
            )
            if any(q["source"] != signature for q in data):
                raise ValueError("changed rollout inputs")
    if which == "branches":
        report = matched(folder, rows, stats, draws)
    else:
        report = analyze(rows, stats, data, draws=draws, panel=panel)
    dest = folder / f"analysis-{which}-{count}-{panel}.json"
    write_json(dest, report)
    print(
        dest, report.get("means", report.get("effects", {}).get("score_20")), flush=True
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "which",
        choices=["ppo", "score-greedy", "branches", "high-ppo", "high-score-greedy"],
    )
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--include-test", action="store_true")
    ap.add_argument("--folder", type=Path, default=Path("runtime/spatial"))
    args = ap.parse_args()
    run(args.folder, args.which, args.count, args.draws, args.include_test)
